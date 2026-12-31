import json
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from jabs.behavior_search.behavior_search_util import (
    BehaviorSearchQuery,
    CustomBoutListSearchQuery,
    LabelBehaviorSearchQuery,
    PredictionBehaviorSearchQuery,
    PredictionSearchKind,
    SearchHit,
    TimelineAnnotationSearchQuery,
    _search_behaviors_gen,
    collect_project_timeline_annotation_tags,
    parse_search_tag_input,
    search_behaviors,
    search_behaviors_page,
)
from jabs.core.enums import ClassifierMode
from jabs.core.types.prediction import BehaviorPrediction, ClassifierMetadata
from jabs.io import save
from jabs.io.labels import LabelDocument, from_v1
from jabs.io.project import ProjectPaths
from jabs.project.prediction_manager import MULTICLASS_PREDICTION_KEY, PredictionManager

_TEST_NUM_FRAMES = 1000


def _label_document(video: str, doc: dict[str, Any] | None) -> LabelDocument | None:
    """Read a format 1 test document as JABS does, filling in the fields the tests leave out.

    The documents only give what each test is about, so ``file``, ``num_frames`` and the
    annotations' ``color`` are added here.
    """
    if doc is None:
        return None
    content = {"file": video, "num_frames": _TEST_NUM_FRAMES, **doc}
    if "annotations" in doc:
        content["annotations"] = [
            {"color": "#000000", **entry} if isinstance(entry, dict) else entry
            for entry in doc["annotations"]
        ]
    return from_v1(content)[0]


def _make_project(
    videos=None,
    annotations=None,
    predictions=None,
    probabilities=None,
    project_settings=None,
    classifier_mode: ClassifierMode = ClassifierMode.BINARY,
    multiclass_predictions: dict[str, tuple] | None = None,
):
    """Helper to build a dummy project with video_manager and prediction_manager"""
    # VideoManager mock
    video_manager = MagicMock()
    video_manager.videos = videos or []
    video_manager.load_label_document.side_effect = lambda video: _label_document(
        video, annotations.get(video) if annotations else None
    )

    # PredictionManager mock
    prediction_manager = MagicMock()

    def load_predictions(video, behavior):
        preds = predictions.get((video, behavior), {}) if predictions else {}
        probs = probabilities.get((video, behavior), {}) if probabilities else {}
        return preds, probs, None

    prediction_manager.load_predictions.side_effect = load_predictions
    prediction_manager.load_multiclass_predictions.side_effect = lambda video: (
        multiclass_predictions or {}
    ).get(video, ({}, {}, {}, None))

    # SettingsManager mock
    settings_manager = MagicMock()
    settings_manager.project_settings = project_settings or {}
    settings_manager.classifier_mode = classifier_mode
    settings_manager.behavior_names = list(settings_manager.project_settings.get("behavior", {}))

    # Project mock
    project = MagicMock()
    project.video_manager = video_manager
    project.prediction_manager = prediction_manager
    project.settings_manager = settings_manager
    return project


def _correct_probs(preds, probs):
    """Move 0.0 - 1.0 probaabilities into 0.5 - 1.0 range based on predictions."""
    probs = probs.copy()
    probs[preds == 0] = 1.0 - probs[preds == 0]

    return probs


# --- LabelBehaviorSearchQuery tests ---


def test_label_query_positive_match():
    """Test positive label query matches correct blocks."""
    annotations = {
        "video1": {
            "labels": {
                "1": {
                    "foo": [
                        {"start": 0, "end": 10, "present": True},
                        {"start": 11, "end": 20, "present": False},
                    ]
                }
            }
        }
    }
    project = _make_project(videos=["video1"], annotations=annotations)
    query = LabelBehaviorSearchQuery(behavior_label="foo", positive=True)
    hits = list(_search_behaviors_gen(project, query))
    assert hits == [
        SearchHit(file="video1", identity="1", behavior="foo", start_frame=0, end_frame=10)
    ]


def test_label_query_negative_match():
    """Test negative label query matches correct blocks."""
    annotations = {
        "video1": {
            "labels": {
                "1": {
                    "foo": [
                        {"start": 0, "end": 10, "present": True},
                        {"start": 11, "end": 20, "present": False},
                    ]
                }
            }
        }
    }
    project = _make_project(videos=["video1"], annotations=annotations)
    query = LabelBehaviorSearchQuery(behavior_label="foo", negative=True)
    hits = list(_search_behaviors_gen(project, query))
    assert hits == [
        SearchHit(file="video1", identity="1", behavior="foo", start_frame=11, end_frame=20)
    ]


def test_label_query_behavior_label_none():
    """Test label query with behavior_label=None matches all behaviors."""
    annotations = {
        "video1": {
            "labels": {
                "1": {
                    "foo": [
                        {"start": 0, "end": 10, "present": True},
                    ],
                    "bar": [
                        {"start": 5, "end": 15, "present": True},
                    ],
                }
            }
        }
    }
    project = _make_project(videos=["video1"], annotations=annotations)
    query = LabelBehaviorSearchQuery(behavior_label=None, positive=True)
    hits = list(_search_behaviors_gen(project, query))
    assert len(hits) == 2
    assert {h.behavior for h in hits} == {"foo", "bar"}


def test_label_query_empty_annotations():
    """Test label query with empty annotations yields nothing."""
    project = _make_project(videos=["video1"], annotations={"video1": {}})
    query = LabelBehaviorSearchQuery(behavior_label="foo", positive=True)
    hits = list(_search_behaviors_gen(project, query))
    assert hits == []


def test_label_query_project_none():
    """Test label query with project=None yields nothing."""
    query = LabelBehaviorSearchQuery(behavior_label="foo", positive=True)
    hits = list(_search_behaviors_gen(None, query))
    assert hits == []


def test_label_query_prefers_unfragmented_labels():
    """Test that unfragmented_labels are preferred over labels if present."""
    annotations = {
        "video1": {
            "labels": {
                "1": {
                    "foo": [
                        {"start": 0, "end": 10, "present": True},  # Should be ignored
                    ]
                }
            },
            "unfragmented_labels": {
                "1": {
                    "foo": [
                        {"start": 20, "end": 30, "present": True},  # Should be used
                    ]
                }
            },
        }
    }
    project = _make_project(videos=["video1"], annotations=annotations)
    query = LabelBehaviorSearchQuery(behavior_label="foo", positive=True)
    hits = list(_search_behaviors_gen(project, query))
    # Only the unfragmented_labels block should be returned
    assert hits == [
        SearchHit(file="video1", identity="1", behavior="foo", start_frame=20, end_frame=30)
    ]


# --- PredictionBehaviorSearchQuery tests ---


def test_prediction_positive_prediction():
    """Test positive prediction search yields correct intervals."""
    preds = {"1": np.array([1, 1, 0, 1, 1])}
    probs = {"1": _correct_probs(preds["1"], np.array([0.9, 0.8, 0.2, 0.95, 0.99]))}
    predictions = {("video1", "foo"): preds}
    probabilities = {("video1", "foo"): probs}
    project_settings = {"behavior": {"foo": {}}}
    project = _make_project(
        videos=["video1"],
        predictions=predictions,
        probabilities=probabilities,
        project_settings=project_settings,
    )
    query = PredictionBehaviorSearchQuery(
        search_kind=PredictionSearchKind.POSITIVE_PREDICTION,
        behavior_label="foo",
    )
    hits = list(_search_behaviors_gen(project, query))
    # Should yield intervals for [0,1] and [3,4]
    assert hits == [
        SearchHit(file="video1", identity="1", behavior="foo", start_frame=0, end_frame=1),
        SearchHit(file="video1", identity="1", behavior="foo", start_frame=3, end_frame=4),
    ]


def test_prediction_negative_prediction():
    """Test negative prediction search yields correct intervals."""
    preds = {"1": np.array([0, 0, 1, 0, 0])}
    probs = {"1": _correct_probs(preds["1"], np.array([0.1, 0.2, 0.8, 0.05, 0.01]))}
    predictions = {("video1", "foo"): preds}
    probabilities = {("video1", "foo"): probs}
    project_settings = {"behavior": {"foo": {}}}
    project = _make_project(
        videos=["video1"],
        predictions=predictions,
        probabilities=probabilities,
        project_settings=project_settings,
    )
    query = PredictionBehaviorSearchQuery(
        search_kind=PredictionSearchKind.NEGATIVE_PREDICTION,
        behavior_label="foo",
    )
    hits = list(_search_behaviors_gen(project, query))
    # Should yield intervals for [0,1] and [3,4]
    assert hits == [
        SearchHit(file="video1", identity="1", behavior="foo", start_frame=0, end_frame=1),
        SearchHit(file="video1", identity="1", behavior="foo", start_frame=3, end_frame=4),
    ]


def test_prediction_probability_range():
    """Test probability range search yields correct intervals."""
    preds = {"1": np.array([1, 1, 0, 1, 0])}
    probs = {"1": _correct_probs(preds["1"], np.array([0.6, 0.7, 0.4, 0.95, 0.2]))}
    predictions = {("video1", "foo"): preds}
    probabilities = {("video1", "foo"): probs}
    project_settings = {"behavior": {"foo": {}}}
    project = _make_project(
        videos=["video1"],
        predictions=predictions,
        probabilities=probabilities,
        project_settings=project_settings,
    )
    query = PredictionBehaviorSearchQuery(
        search_kind=PredictionSearchKind.PROBABILITY_RANGE,
        behavior_label="foo",
        prob_greater_value=0.5,
    )
    hits = list(_search_behaviors_gen(project, query))
    # Should yield intervals for [0,1] and [3,3]
    assert hits == [
        SearchHit(file="video1", identity="1", behavior="foo", start_frame=0, end_frame=1),
        SearchHit(file="video1", identity="1", behavior="foo", start_frame=3, end_frame=3),
    ]


def test_prediction_min_contiguous_frames():
    """Test min_contiguous_frames filters out short intervals."""
    preds = {"1": np.array([1, 1, 0, 1, 1])}
    probs = {"1": _correct_probs(preds["1"], np.array([0.9, 0.8, 0.2, 0.95, 0.99]))}
    predictions = {("video1", "foo"): preds}
    probabilities = {("video1", "foo"): probs}
    project_settings = {"behavior": {"foo": {}}}
    project = _make_project(
        videos=["video1"],
        predictions=predictions,
        probabilities=probabilities,
        project_settings=project_settings,
    )
    query = PredictionBehaviorSearchQuery(
        search_kind=PredictionSearchKind.POSITIVE_PREDICTION,
        behavior_label="foo",
        min_contiguous_frames=2,
    )
    hits = list(_search_behaviors_gen(project, query))
    # Only [0,1] and [3,4], both length 2, so both should be included
    assert hits == [
        SearchHit(file="video1", identity="1", behavior="foo", start_frame=0, end_frame=1),
        SearchHit(file="video1", identity="1", behavior="foo", start_frame=3, end_frame=4),
    ]
    # Now require 3 frames, should yield nothing
    query2 = PredictionBehaviorSearchQuery(
        search_kind=PredictionSearchKind.POSITIVE_PREDICTION,
        behavior_label="foo",
        min_contiguous_frames=3,
    )
    hits2 = list(_search_behaviors_gen(project, query2))
    assert hits2 == []


def test_prediction_max_contiguous_frames():
    """Test max_contiguous_frames filters out long intervals."""
    preds = {"1": np.array([1, 1, 1, 0, 1])}
    probs = {"1": _correct_probs(preds["1"], np.array([0.9, 0.85, 0.88, 0.1, 0.95]))}
    predictions = {("video1", "foo"): preds}
    probabilities = {("video1", "foo"): probs}
    project_settings = {"behavior": {"foo": {}}}

    project = _make_project(
        videos=["video1"],
        predictions=predictions,
        probabilities=probabilities,
        project_settings=project_settings,
    )

    # Interval [0,2] has length 3, should be excluded with max=2
    # Interval [4,4] has length 1, should be included
    query = PredictionBehaviorSearchQuery(
        search_kind=PredictionSearchKind.POSITIVE_PREDICTION,
        behavior_label="foo",
        max_contiguous_frames=2,
    )
    hits = list(_search_behaviors_gen(project, query))
    assert hits == [
        SearchHit(file="video1", identity="1", behavior="foo", start_frame=4, end_frame=4)
    ]


def test_prediction_min_max_contiguous_frames():
    """Test min and max contiguous frames together filter intervals correctly."""
    preds = {"1": np.array([1, 1, 1, 0, 1, 1, 0, 1])}
    probs = {
        "1": _correct_probs(preds["1"], np.array([0.9, 0.85, 0.88, 0.1, 0.92, 0.93, 0.05, 0.91]))
    }
    predictions = {("video1", "foo"): preds}
    probabilities = {("video1", "foo"): probs}
    project_settings = {"behavior": {"foo": {}}}

    project = _make_project(
        videos=["video1"],
        predictions=predictions,
        probabilities=probabilities,
        project_settings=project_settings,
    )

    # Intervals:
    # [0,2] -> length 3 (too long)
    # [4,5] -> length 2 (OK)
    # [7,7] -> length 1 (too short if min=2)

    query = PredictionBehaviorSearchQuery(
        search_kind=PredictionSearchKind.POSITIVE_PREDICTION,
        behavior_label="foo",
        min_contiguous_frames=2,
        max_contiguous_frames=2,
    )
    hits = list(_search_behaviors_gen(project, query))
    assert hits == [
        SearchHit(file="video1", identity="1", behavior="foo", start_frame=4, end_frame=5)
    ]


def test_prediction_size_mismatch():
    """Test prediction/probabilities size mismatch skips animal."""
    preds = {"1": np.array([1, 1, 0])}
    probs = {"1": np.array([0.9, 0.8])}
    predictions = {("video1", "foo"): preds}
    probabilities = {("video1", "foo"): probs}
    project_settings = {"behavior": {"foo": {}}}
    project = _make_project(
        videos=["video1"],
        predictions=predictions,
        probabilities=probabilities,
        project_settings=project_settings,
    )
    query = PredictionBehaviorSearchQuery(
        search_kind=PredictionSearchKind.POSITIVE_PREDICTION,
        behavior_label="foo",
    )
    hits = list(_search_behaviors_gen(project, query))
    assert hits == []


def test_prediction_empty_predictions():
    """Test empty predictions/probabilities yields nothing."""
    preds = {"1": np.array([])}
    probs = {"1": np.array([])}
    predictions = {("video1", "foo"): preds}
    probabilities = {("video1", "foo"): probs}
    project_settings = {"behavior": {"foo": {}}}
    project = _make_project(
        videos=["video1"],
        predictions=predictions,
        probabilities=probabilities,
        project_settings=project_settings,
    )
    query = PredictionBehaviorSearchQuery(
        search_kind=PredictionSearchKind.POSITIVE_PREDICTION,
        behavior_label="foo",
    )
    hits = list(_search_behaviors_gen(project, query))
    assert hits == []


def test_prediction_behavior_label_none():
    """Test prediction query with behavior_label=None searches all behaviors."""
    preds = {"1": np.array([1, 1, 0])}
    probs = {"1": _correct_probs(preds["1"], np.array([0.9, 0.8, 0.2]))}
    # probs = {"1": np.array([0.9, 0.8, 0.2])}
    predictions = {("video1", "foo"): preds, ("video1", "bar"): preds}
    probabilities = {("video1", "foo"): probs, ("video1", "bar"): probs}
    project_settings = {"behavior": {"foo": {}, "bar": {}}}
    project = _make_project(
        videos=["video1"],
        predictions=predictions,
        probabilities=probabilities,
        project_settings=project_settings,
    )
    query = PredictionBehaviorSearchQuery(
        search_kind=PredictionSearchKind.POSITIVE_PREDICTION,
        behavior_label=None,
    )
    hits = list(_search_behaviors_gen(project, query))
    # Should yield intervals for both behaviors
    assert len(hits) == 2
    assert {h.behavior for h in hits} == {"foo", "bar"}


def test_unknown_query_type():
    """Test unknown query type raises ValueError."""

    class DummyQuery:
        pass

    project = _make_project(videos=["video1"])
    with pytest.raises(ValueError):
        list(_search_behaviors_gen(project, DummyQuery()))


# --- TimelineAnnotationSearchQuery tests ---


def test_timeline_annotation_search_tag_match():
    """Test timeline annotation search matches correct tag."""
    annotations = {
        "video1": {
            "annotations": [
                {"start": 0, "end": 10, "tag": "foo", "identity": "1"},
                {"start": 11, "end": 20, "tag": "bar", "identity": "2"},
            ]
        }
    }
    project = _make_project(videos=["video1"], annotations=annotations)
    query = TimelineAnnotationSearchQuery(tag="foo")
    hits = list(_search_behaviors_gen(project, query))
    assert hits == [
        SearchHit(file="video1", identity="1", behavior=None, start_frame=0, end_frame=10)
    ]


def test_timeline_annotation_search_tag_none():
    """Test timeline annotation search with tag=None matches all annotations."""
    annotations = {
        "video1": {
            "annotations": [
                {"start": 0, "end": 10, "tag": "foo", "identity": "1"},
                {"start": 11, "end": 20, "tag": "bar", "identity": "2"},
            ]
        }
    }
    project = _make_project(videos=["video1"], annotations=annotations)
    query = TimelineAnnotationSearchQuery(tag=None)
    hits = list(_search_behaviors_gen(project, query))
    assert hits == [
        SearchHit(file="video1", identity="1", behavior=None, start_frame=0, end_frame=10),
        SearchHit(file="video1", identity="2", behavior=None, start_frame=11, end_frame=20),
    ]


def test_timeline_annotation_search_min_max_contiguous_frames():
    """Test timeline annotation search with min/max contiguous frames filters intervals."""
    annotations = {
        "video1": {
            "annotations": [
                {"start": 0, "end": 2, "tag": "foo", "identity": "1"},  # length 3
                {"start": 3, "end": 3, "tag": "foo", "identity": "1"},  # length 1
                {"start": 4, "end": 7, "tag": "foo", "identity": "1"},  # length 4
            ]
        }
    }
    project = _make_project(videos=["video1"], annotations=annotations)
    query = TimelineAnnotationSearchQuery(
        tag="foo", min_contiguous_frames=2, max_contiguous_frames=3
    )
    hits = list(_search_behaviors_gen(project, query))
    # Only [0,2] (length 3) should be included
    assert hits == [
        SearchHit(file="video1", identity="1", behavior=None, start_frame=0, end_frame=2)
    ]


def test_timeline_annotation_search_empty_annotations():
    """Test timeline annotation search with empty annotations yields nothing."""
    project = _make_project(videos=["video1"], annotations={"video1": {}})
    query = TimelineAnnotationSearchQuery(tag="foo")
    hits = list(_search_behaviors_gen(project, query))
    assert hits == []


def test_timeline_annotation_search_query_none():
    """Test timeline annotation search with search_query=None yields nothing."""
    project = _make_project(videos=["video1"])
    hits = list(_search_behaviors_gen(project, None))
    assert hits == []


def test_timeline_annotation_search_extracts_hashtags_case_insensitively() -> None:
    """Timeline annotation search matches primary tags and description #hashtags ignoring case."""
    annotations = {
        "video1": {
            "annotations": [
                {
                    "start": 10,
                    "end": 20,
                    "tag": "Shake",
                    "description": "#Shake head tremor, mouse looks #Sick",
                    "identity": 1,
                },
                {
                    "start": 30,
                    "end": 35,
                    "tag": "note",
                    "description": "Clear #Exemplar bout",
                    "identity": 0,
                },
            ]
        }
    }
    project = _make_project(videos=["video1"], annotations=annotations)

    assert search_behaviors(project, TimelineAnnotationSearchQuery(tag="shake")) == [
        SearchHit(file="video1", identity="1", behavior=None, start_frame=10, end_frame=20)
    ]
    assert search_behaviors(project, TimelineAnnotationSearchQuery(tag="#SICK")) == [
        SearchHit(file="video1", identity="1", behavior=None, start_frame=10, end_frame=20)
    ]
    assert search_behaviors(project, TimelineAnnotationSearchQuery(tag="EXEMPLAR")) == [
        SearchHit(file="video1", identity="0", behavior=None, start_frame=30, end_frame=35)
    ]


def test_timeline_annotation_search_multi_tag_any_and_all_without_duplicates() -> None:
    """Multi-tag queries support OR and AND matching and emit one SearchHit per annotation."""
    annotations = {
        "video1": {
            "annotations": [
                {
                    "start": 5,
                    "end": 12,
                    "tag": "Shake",
                    "description": "Mouse also looks #sick",
                    "identity": 1,
                },
                {
                    "start": 20,
                    "end": 25,
                    "tag": "note",
                    "description": "Isolated #SHAKE bout",
                    "identity": 2,
                },
                {
                    "start": 40,
                    "end": 42,
                    "tag": "note",
                    "description": "Pose #id_swap",
                    "identity": None,
                },
            ]
        }
    }
    project = _make_project(videos=["video1"], annotations=annotations)

    any_query = TimelineAnnotationSearchQuery(tags=("#SICK", "shake"), match_all=False)
    assert hash(any_query) is not None
    assert search_behaviors(project, any_query) == [
        SearchHit(file="video1", identity="1", behavior=None, start_frame=5, end_frame=12),
        SearchHit(file="video1", identity="2", behavior=None, start_frame=20, end_frame=25),
    ]

    raw_list_tags: object = ["#Shake", "SICK"]
    all_query = TimelineAnnotationSearchQuery(
        tags=raw_list_tags,  # runtime list coerced to tuple in __post_init__
        match_all=True,
    )
    assert isinstance(all_query.tags, tuple)
    assert hash(all_query) is not None
    assert search_behaviors(project, all_query) == [
        SearchHit(file="video1", identity="1", behavior=None, start_frame=5, end_frame=12)
    ]


@pytest.mark.parametrize(
    "bad_query",
    [
        TimelineAnnotationSearchQuery(tag=""),
        TimelineAnnotationSearchQuery(tag="   "),
        TimelineAnnotationSearchQuery(tag="#"),
        TimelineAnnotationSearchQuery(tag="##shake"),
        TimelineAnnotationSearchQuery(tag="bad tag!"),
        TimelineAnnotationSearchQuery(tags=("shake", "missing"), match_all=True),
    ],
    ids=["empty", "spaces", "bare-hash", "double-hash", "invalid-chars", "unmatched-and"],
)
def test_timeline_annotation_search_invalid_or_unmatched_tag_returns_empty(
    bad_query: TimelineAnnotationSearchQuery,
) -> None:
    """Explicit invalid or unmatched tag filters return zero hits rather than matching all."""
    annotations = {
        "video1": {
            "annotations": [
                {"start": 0, "end": 10, "tag": "shake", "description": "#sick", "identity": 1}
            ]
        }
    }
    project = _make_project(videos=["video1"], annotations=annotations)
    assert search_behaviors(project, bad_query) == []


def test_parse_search_tag_input_splits_dedupes_and_flags_invalid_tokens() -> None:
    """parse_search_tag_input() normalizes valid tags and isolates invalid tokens."""
    assert parse_search_tag_input("   ") == ((), ())
    valid, invalid = parse_search_tag_input("#Shake, SICK; #shake #2a_check 40")
    assert valid == ("shake", "sick", "2a_check", "40")
    assert invalid == ()

    valid_mixed, invalid_mixed = parse_search_tag_input("#shake, #, ##dup, bad!tag, #sick")
    assert valid_mixed == ("shake", "sick")
    assert invalid_mixed == ("#", "##dup", "bad!tag")


def test_timeline_annotation_search_query_rejects_bare_string_tags() -> None:
    """Passing a bare string to tags= raises TypeError instead of splitting into characters."""
    bad_tags: object = "#shake"
    with pytest.raises(TypeError, match="sequence of tag strings"):
        TimelineAnnotationSearchQuery(tags=bad_tags)


def test_collect_project_tags_includes_hashtags_and_respects_cancellation() -> None:
    """Tag collector gathers primary tags and description #hashtags and stops when cancelled."""
    annotations = {
        "vid_b.mp4": {
            "annotations": [
                {
                    "start": 10,
                    "end": 20,
                    "tag": "note",
                    "description": "Mouse #2 looks #Sick and #shake",
                },
                {
                    "start": 50,
                    "end": 10,
                    "tag": "reversed_ignored",
                    "description": "#ignored_hashtag",
                },
            ]
        },
        "vid_a.mp4": {
            "annotations": [
                {
                    "start": 0,
                    "end": 5,
                    "tag": "Shake",
                    "description": "Strong bout with #id_swap",
                },
                {
                    "start": 6,
                    "end": 8,
                    "tag": "remap-split",
                },
            ]
        },
    }
    project = _make_project(videos=["vid_b.mp4", "vid_a.mp4"], annotations=annotations)
    assert collect_project_timeline_annotation_tags(project) == [
        "id_swap",
        "note",
        "remap-split",
        "Shake",
        "sick",
    ]

    cancelled = threading.Event()
    cancelled.set()
    assert collect_project_timeline_annotation_tags(project, cancel_event=cancelled) == []


# --- result ordering tests ---


def test_search_results_sorted_by_frame_before_identity() -> None:
    """Hits are ordered by file then start frame, so a binary search by frame works.

    ``SearchBarWidget`` finds the hit at the playhead with a binary search keyed only
    on (file, frame range). Ordering by identity ahead of the frame would interleave a
    video's hits and break "find next"/"find previous".
    """
    annotations = {
        "video2": {
            "labels": {
                "1": {"foo": [{"start": 0, "end": 5, "present": True}]},
            }
        },
        "video1": {
            "labels": {
                "2": {"foo": [{"start": 0, "end": 5, "present": True}]},
                "1": {"foo": [{"start": 10, "end": 15, "present": True}]},
            }
        },
    }
    project = _make_project(videos=["video1", "video2"], annotations=annotations)
    query = LabelBehaviorSearchQuery(behavior_label="foo", positive=True)

    hits = search_behaviors(project, query)

    assert [(hit.file, hit.start_frame, hit.identity) for hit in hits] == [
        ("video1", 0, "2"),
        ("video1", 10, "1"),
        ("video2", 0, "1"),
    ]


def test_search_results_sort_identities_numerically() -> None:
    """Identities that all parse as ints are ordered numerically, not as strings."""
    annotations = {
        "video1": {
            "labels": {
                "10": {"foo": [{"start": 0, "end": 5, "present": True}]},
                "2": {"foo": [{"start": 0, "end": 5, "present": True}]},
            }
        }
    }
    project = _make_project(videos=["video1"], annotations=annotations)
    query = LabelBehaviorSearchQuery(behavior_label="foo", positive=True)

    hits = search_behaviors(project, query)

    assert [hit.identity for hit in hits] == ["2", "10"]


def test_search_results_sort_falls_back_to_string_identities() -> None:
    """A non-numeric identity makes every identity sort as a string instead.

    Labels and annotations only have numeric identities, so the hits come from a
    custom bout list, the one source of an identity that is not a number.
    """
    project = _make_project(videos=["video1"])
    query = CustomBoutListSearchQuery(
        hits=tuple(
            SearchHit(file="video1", identity=identity, behavior="foo", start_frame=0, end_frame=5)
            for identity in ("mouse", "2", "10")
        ),
        preserve_rank_order=False,
    )

    hits = search_behaviors(project, query)

    assert [hit.identity for hit in hits] == ["10", "2", "mouse"]


def test_search_results_sort_handles_missing_identity() -> None:
    """Timeline annotations without an identity sort without raising."""
    annotations = {
        "video1": {
            "annotations": [
                {"start": 10, "end": 15, "tag": "foo", "identity": 1},
                {"start": 0, "end": 5, "tag": "foo"},
            ]
        }
    }
    project = _make_project(videos=["video1"], annotations=annotations)
    query = TimelineAnnotationSearchQuery(tag="foo")

    hits = search_behaviors(project, query)

    assert [(hit.start_frame, hit.identity) for hit in hits] == [(0, None), (10, "1")]


def test_search_results_sort_ties_on_same_start_frame_and_none_behavior() -> None:
    """Co-starting timeline hits (behavior=None) sort deterministically by end_frame without TypeError."""
    annotations = {
        "video1": {
            "annotations": [
                {"id": "a2", "start": 10, "end": 50, "tag": "shake", "identity": 1},
                {"id": "a1", "start": 10, "end": 10, "tag": "sick", "identity": 1},
                {"id": "v2", "start": 5, "end": 20, "tag": "note"},
                {"id": "v1", "start": 5, "end": 5, "tag": "exemplar"},
            ]
        }
    }
    project = _make_project(videos=["video1"], annotations=annotations)
    hits = search_behaviors(project, TimelineAnnotationSearchQuery(tag=None))
    assert [(h.start_frame, h.end_frame, h.identity) for h in hits] == [
        (5, 5, None),
        (5, 20, None),
        (10, 10, "1"),
        (10, 50, "1"),
    ]

    # Numeric-only identity tie with behavior=None vs named behavior also sorts cleanly.
    mixed_query = CustomBoutListSearchQuery(
        hits=(
            SearchHit(
                file="video1", identity="1", behavior="Grooming", start_frame=10, end_frame=20
            ),
            SearchHit(file="video1", identity="1", behavior=None, start_frame=10, end_frame=20),
            SearchHit(file="video1", identity="1", behavior=None, start_frame=10, end_frame=12),
        ),
        preserve_rank_order=False,
    )
    mixed_hits = search_behaviors(project, mixed_query)
    assert [(h.start_frame, h.end_frame, h.behavior) for h in mixed_hits] == [
        (10, 12, None),
        (10, 20, None),
        (10, 20, "Grooming"),
    ]


def test_timeline_annotation_search_matches_explicit_hashtags_list() -> None:
    """Explicit hashtags lists stored on annotation entries are searchable and collected."""
    annotations = {
        "video1": {
            "annotations": [
                {
                    "start": 5,
                    "end": 15,
                    "tag": "note",
                    "hashtags": ["s7_cross_study_extreme"],
                    "description": "Cross study clip",
                }
            ]
        }
    }
    project = _make_project(videos=["video1"], annotations=annotations)

    assert collect_project_timeline_annotation_tags(project) == ["note", "s7_cross_study_extreme"]

    hits = search_behaviors(project, TimelineAnnotationSearchQuery(tag="s7_cross_study_extreme"))
    assert [(h.file, h.start_frame, h.end_frame) for h in hits] == [("video1", 5, 15)]


# --- video and identity filters ---


def _hit_keys(hits: list[SearchHit] | tuple[SearchHit, ...]) -> list[tuple]:
    """Return the video, identity, behavior and frames of each hit."""
    return [(h.file, h.identity, h.behavior, h.start_frame, h.end_frame) for h in hits]


def _label_block(start: int, end: int, *, present: bool = True) -> dict:
    """Return one labeled bout in the annotation file format."""
    return {"start": start, "end": end, "present": present}


@pytest.fixture
def two_video_project() -> MagicMock:
    """Two videos with two identities each, holding labels, predictions and annotations."""
    videos = ["a.mp4", "b.mp4"]
    preds = {0: np.array([1, 1, 0, 0]), 1: np.array([0, 1, 1, 1])}
    probs = {0: np.array([0.9, 0.8, 0.7, 0.6]), 1: np.array([0.9, 0.6, 0.7, 0.8])}
    return _make_project(
        videos=videos,
        annotations={
            video: {
                "labels": {
                    "0": {"foo": [_label_block(0, 5)]},
                    "1": {"foo": [_label_block(10, 15)]},
                },
                "annotations": [
                    {"start": 1, "end": 2, "tag": "note", "color": "#ff0000", "identity": 0},
                    {"start": 3, "end": 4, "tag": "note", "color": "#ff0000", "identity": 1},
                    {"start": 5, "end": 6, "tag": "note", "color": "#ff0000", "identity": None},
                ],
            }
            for video in videos
        },
        predictions={(video, "foo"): preds for video in videos},
        probabilities={(video, "foo"): probs for video in videos},
        project_settings={"behavior": {"foo": {}}},
    )


_LABEL_QUERY = LabelBehaviorSearchQuery(behavior_label="foo", positive=True)
_PREDICTION_QUERY = PredictionBehaviorSearchQuery(
    search_kind=PredictionSearchKind.POSITIVE_PREDICTION, behavior_label="foo"
)
_ANNOTATION_QUERY = TimelineAnnotationSearchQuery(tag="note")
_CUSTOM_QUERY = CustomBoutListSearchQuery(
    hits=(
        SearchHit("b.mp4", "1", "foo", 50, 60),
        SearchHit("a.mp4", "0", "foo", 70, 80),
        SearchHit("b.mp4", "0", "foo", 10, 20),
    )
)

_FILTERED_QUERIES = pytest.mark.parametrize(
    "query",
    [_LABEL_QUERY, _PREDICTION_QUERY, _ANNOTATION_QUERY, _CUSTOM_QUERY],
    ids=["label", "prediction", "annotation", "custom"],
)


@_FILTERED_QUERIES
def test_video_filter_keeps_only_the_hits_in_those_videos(
    two_video_project: MagicMock, query: BehaviorSearchQuery
) -> None:
    """A video filter gives the unfiltered hits minus those in other videos."""
    all_hits = search_behaviors(two_video_project, query)
    hits = search_behaviors(two_video_project, query, videos=["b.mp4"])

    assert hits == [hit for hit in all_hits if hit.file == "b.mp4"]
    assert 0 < len(hits) < len(all_hits)


@_FILTERED_QUERIES
@pytest.mark.parametrize("identity", [1, "1"], ids=["int", "str"])
def test_identity_filter_keeps_only_the_hits_of_those_identities(
    two_video_project: MagicMock, query: BehaviorSearchQuery, identity: int | str
) -> None:
    """An identity filter gives the unfiltered hits minus those of other identities.

    An annotation that isn't tied to an identity is left out too.
    """
    all_hits = search_behaviors(two_video_project, query)
    hits = search_behaviors(two_video_project, query, identities=[identity])

    assert hits == [hit for hit in all_hits if hit.identity == "1"]
    assert 0 < len(hits) < len(all_hits)


@_FILTERED_QUERIES
def test_video_and_identity_filters_combine(
    two_video_project: MagicMock, query: BehaviorSearchQuery
) -> None:
    """Both filters have to match, and an empty filter matches nothing."""
    hits = search_behaviors(two_video_project, query, videos={"b.mp4"}, identities={0})

    assert {(hit.file, hit.identity) for hit in hits} == {("b.mp4", "0")}
    assert search_behaviors(two_video_project, query, videos=[]) == []
    assert search_behaviors(two_video_project, query, identities=[]) == []


def test_video_filter_does_not_read_the_other_videos(two_video_project: MagicMock) -> None:
    """Limiting a search to one video saves reading the rest of the project."""
    for query in (_LABEL_QUERY, _ANNOTATION_QUERY, _PREDICTION_QUERY):
        search_behaviors(two_video_project, query, videos=["b.mp4"])

    annotation_reads = two_video_project.video_manager.load_label_document.call_args_list
    assert [call.args for call in annotation_reads] == [("b.mp4",), ("b.mp4",)]
    prediction_reads = two_video_project.prediction_manager.load_predictions.call_args_list
    assert [call.args for call in prediction_reads] == [("b.mp4", "foo")]


def test_unknown_video_in_filter_raises(two_video_project: MagicMock) -> None:
    """A misspelled video name is reported instead of looking like a search with no hits."""
    with pytest.raises(ValueError, match=r"Not in the project: c\.mp4, d\.mp4"):
        search_behaviors(two_video_project, _LABEL_QUERY, videos=["d.mp4", "a.mp4", "c.mp4"])


@pytest.mark.parametrize("filters", [{"videos": "a.mp4"}, {"identities": "10"}])
def test_bare_string_filter_raises(two_video_project: MagicMock, filters: dict[str, str]) -> None:
    """A single string isn't taken as a collection of its characters."""
    with pytest.raises(TypeError, match="must be a collection"):
        search_behaviors(two_video_project, _LABEL_QUERY, **filters)


# --- paging ---


@pytest.mark.parametrize(
    ("limit", "offset", "expected"),
    [
        (None, 0, slice(None)),
        (2, 0, slice(0, 2)),
        (2, 1, slice(1, 3)),
        (3, 2, slice(2, 4)),
        (None, 3, slice(3, 4)),
        (0, 0, slice(0, 0)),
        (2, 10, slice(0, 0)),
    ],
    ids=["all", "first", "middle", "last-partial", "offset-only", "count-only", "past-the-end"],
)
def test_search_page_returns_a_slice_and_the_total(
    two_video_project: MagicMock, limit: int | None, offset: int, expected: slice
) -> None:
    """A page holds the requested part of the full, ordered hit list, and its total."""
    all_hits = search_behaviors(two_video_project, _LABEL_QUERY)
    assert len(all_hits) == 4

    page = search_behaviors_page(two_video_project, _LABEL_QUERY, limit=limit, offset=offset)

    assert list(page.hits) == all_hits[expected]
    assert page.returned_hits == len(all_hits[expected])
    assert page.total_hits == 4
    assert page.offset == offset


def test_search_page_counts_only_the_filtered_hits(two_video_project: MagicMock) -> None:
    """The total of a filtered page is the number of hits that pass the filters."""
    page = search_behaviors_page(
        two_video_project, _LABEL_QUERY, videos=["b.mp4"], identities=[0, 1], limit=1
    )

    assert _hit_keys(page.hits) == [("b.mp4", "0", "foo", 0, 5)]
    assert page.total_hits == 2


@pytest.mark.parametrize(
    ("limits", "message"),
    [({"limit": -1}, "limit must not be negative"), ({"offset": -1}, "offset must not be")],
    ids=["limit", "offset"],
)
def test_search_page_rejects_negative_limits(
    two_video_project: MagicMock, limits: dict[str, int], message: str
) -> None:
    """A negative limit or offset would otherwise slice from the end of the list."""
    with pytest.raises(ValueError, match=message):
        search_behaviors_page(two_video_project, _LABEL_QUERY, **limits)


def test_search_page_serializes_to_json(two_video_project: MagicMock) -> None:
    """A page holds plain Python values, so an API can return it as JSON."""
    page = search_behaviors_page(two_video_project, _PREDICTION_QUERY, limit=1)

    document = json.loads(json.dumps(asdict(page)))

    assert document["total_hits"] == 4
    assert document["hits"][0]["file"] == "a.mp4"
    assert document["hits"][0]["mean_probability"] == pytest.approx(0.85)


# --- probability statistics ---


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        # frames 0-1, then frame 5, which is the last one
        (PredictionSearchKind.POSITIVE_PREDICTION, [(0.8, 0.7, 0.9), (0.6, 0.6, 0.6)]),
        # frames 2-3: saved as the probability of "not behavior", reported as the behavior's
        (PredictionSearchKind.NEGATIVE_PREDICTION, [(0.15, 0.1, 0.2)]),
    ],
    ids=["positive", "negative"],
)
def test_prediction_hits_report_behavior_probability(
    kind: PredictionSearchKind, expected: list[tuple[float, float, float]]
) -> None:
    """Each hit has the mean, minimum and maximum probability of the behavior in its frames."""
    project = _make_project(
        videos=["video1"],
        predictions={("video1", "foo"): {0: np.array([1, 1, 0, 0, -1, 1])}},
        probabilities={("video1", "foo"): {0: np.array([0.9, 0.7, 0.8, 0.9, 0.0, 0.6])}},
    )

    hits = search_behaviors(
        project, PredictionBehaviorSearchQuery(search_kind=kind, behavior_label="foo")
    )

    stats = [(h.mean_probability, h.min_probability, h.max_probability) for h in hits]
    assert stats == [pytest.approx(values) for values in expected]


def test_probability_statistics_cover_the_hits_left_by_the_length_limits() -> None:
    """Dropping short bouts doesn't shift the statistics of the ones that are kept."""
    project = _make_project(
        videos=["video1"],
        predictions={("video1", "foo"): {0: np.array([1, 0, 1, 1, 0, 1, 0, 1, 1])}},
        probabilities={
            ("video1", "foo"): {0: np.array([0.99, 0.9, 0.6, 0.8, 0.9, 0.99, 0.9, 0.7, 0.9])}
        },
    )

    hits = search_behaviors(
        project,
        PredictionBehaviorSearchQuery(
            search_kind=PredictionSearchKind.POSITIVE_PREDICTION,
            behavior_label="foo",
            min_contiguous_frames=2,
        ),
    )

    assert [(h.start_frame, h.mean_probability) for h in hits] == [
        (2, pytest.approx(0.7)),
        (7, pytest.approx(0.8)),
    ]


def test_only_prediction_hits_have_probabilities(two_video_project: MagicMock) -> None:
    """Labels and annotations have no probability."""
    for query in (_LABEL_QUERY, _ANNOTATION_QUERY):
        hits = search_behaviors(two_video_project, query)
        assert {h.mean_probability for h in hits} == {None}
        assert {h.min_probability for h in hits} == {None}
        assert {h.max_probability for h in hits} == {None}


def test_mean_probability_is_never_outside_the_range() -> None:
    """Rounding doesn't put the mean of equal probabilities above or below all of them."""
    project = _make_project(
        videos=["video1"],
        predictions={("video1", "foo"): {i: np.ones(i + 1, dtype=np.int8) for i in range(50)}},
        probabilities={("video1", "foo"): {i: np.full(i + 1, 0.95) for i in range(50)}},
    )

    hits = search_behaviors(project, _PREDICTION_QUERY)

    assert len(hits) == 50
    assert all(h.min_probability <= h.mean_probability <= h.max_probability for h in hits)


# --- multi-class projects ---


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            LabelBehaviorSearchQuery(behavior_label="Walk", positive=True),
            [("Walk", 0, 9)],
        ),
        (
            LabelBehaviorSearchQuery(behavior_label="Walk", negative=True),
            [("None", 20, 29)],
        ),
        (
            LabelBehaviorSearchQuery(behavior_label="Walk", positive=True, negative=True),
            [("Walk", 0, 9), ("None", 20, 29)],
        ),
        (
            LabelBehaviorSearchQuery(positive=True),
            [("Walk", 0, 9), ("Run", 10, 19)],
        ),
        (
            LabelBehaviorSearchQuery(negative=True),
            [("None", 20, 29)],
        ),
        (
            LabelBehaviorSearchQuery(positive=True, negative=True),
            [("Walk", 0, 9), ("Run", 10, 19), ("None", 20, 29)],
        ),
        (
            LabelBehaviorSearchQuery(behavior_label="None", positive=True),
            [("None", 20, 29)],
        ),
        (
            LabelBehaviorSearchQuery(behavior_label="None", negative=True),
            [],
        ),
        (
            LabelBehaviorSearchQuery(behavior_label="Wlak", positive=True, negative=True),
            [],
        ),
    ],
    ids=[
        "positive",
        "negative",
        "both",
        "all-positive",
        "all-negative",
        "all-both",
        "none-positive",
        "none-negative",
        "unknown-behavior",
    ],
)
def test_multiclass_label_search(
    query: LabelBehaviorSearchQuery, expected: list[tuple[str, int, int]]
) -> None:
    """Negative labels are the "None" labels, not what binary mode left on a behavior."""
    project = _make_project(
        videos=["video1"],
        annotations={
            "video1": {
                "labels": {
                    "0": {
                        "Walk": [_label_block(0, 9), _label_block(40, 49, present=False)],
                        "Run": [_label_block(10, 19)],
                        "None": [_label_block(20, 29)],
                    }
                }
            }
        },
        project_settings={"behavior": {"Run": {}, "Walk": {}}},
        classifier_mode=ClassifierMode.MULTICLASS,
    )

    assert _hit_keys(search_behaviors(project, query)) == [
        ("video1", "0", behavior, start, end) for behavior, start, end in expected
    ]


def test_binary_label_search_treats_none_like_any_other_behavior() -> None:
    """The "None" labels only stand for negative labels in multi-class mode."""
    project = _make_project(
        videos=["video1"],
        annotations={"video1": {"labels": {"0": {"None": [_label_block(0, 9)]}}}},
    )

    assert len(search_behaviors(project, LabelBehaviorSearchQuery(positive=True))) == 1
    assert search_behaviors(project, LabelBehaviorSearchQuery(negative=True)) == []


# class indices for frames 0-6: Walk, Walk, None, Run, Run, no prediction, Walk
_MULTICLASS_PREDICTIONS = np.array([1, 1, 0, 2, 2, -1, 1], dtype=np.int8)
_MULTICLASS_PROBABILITIES = np.array(
    [
        [0.05, 0.90, 0.05],
        [0.10, 0.80, 0.10],
        [0.75, 0.15, 0.10],
        [0.05, 0.25, 0.70],
        [0.02, 0.03, 0.95],
        [0.00, 0.00, 0.00],
        [0.30, 0.40, 0.30],
    ],
    dtype=np.float32,
)


def _multiclass_prediction_project(**kwargs: Any) -> MagicMock:
    """Return a multi-class project with predictions for one video and identity."""
    return _make_project(
        videos=["video1"],
        project_settings={"behavior": {"Run": {}, "Walk": {}}},
        classifier_mode=ClassifierMode.MULTICLASS,
        multiclass_predictions={
            "video1": (
                {0: _MULTICLASS_PREDICTIONS},
                {0: _MULTICLASS_PROBABILITIES},
                {},
                ["None", "Walk", "Run"],
            )
        },
        **kwargs,
    )


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            PredictionBehaviorSearchQuery(PredictionSearchKind.POSITIVE_PREDICTION, "Walk"),
            [("Walk", 0, 1, (0.85, 0.8, 0.9)), ("Walk", 6, 6, (0.4, 0.4, 0.4))],
        ),
        (
            PredictionBehaviorSearchQuery(PredictionSearchKind.NEGATIVE_PREDICTION, "Walk"),
            [("Walk", 2, 4, (0.43 / 3, 0.03, 0.25))],
        ),
        (
            PredictionBehaviorSearchQuery(PredictionSearchKind.POSITIVE_PREDICTION),
            [
                ("Walk", 0, 1, (0.85, 0.8, 0.9)),
                ("Run", 3, 4, (0.825, 0.7, 0.95)),
                ("Walk", 6, 6, (0.4, 0.4, 0.4)),
            ],
        ),
        (
            PredictionBehaviorSearchQuery(PredictionSearchKind.POSITIVE_PREDICTION, "None"),
            [("None", 2, 2, (0.75, 0.75, 0.75))],
        ),
        (
            # the probability is the class's own, whichever class was predicted
            PredictionBehaviorSearchQuery(
                PredictionSearchKind.PROBABILITY_RANGE,
                "Walk",
                prob_greater_value=0.2,
                prob_less_value=0.5,
            ),
            [("Walk", 3, 3, (0.25, 0.25, 0.25)), ("Walk", 6, 6, (0.4, 0.4, 0.4))],
        ),
        (
            # frame 5 has a probability of 0, but no prediction
            PredictionBehaviorSearchQuery(
                PredictionSearchKind.PROBABILITY_RANGE, "Walk", prob_less_value=0.1
            ),
            [("Walk", 4, 4, (0.03, 0.03, 0.03))],
        ),
        (
            PredictionBehaviorSearchQuery(
                PredictionSearchKind.POSITIVE_PREDICTION, "Walk", min_contiguous_frames=2
            ),
            [("Walk", 0, 1, (0.85, 0.8, 0.9))],
        ),
        (
            PredictionBehaviorSearchQuery(PredictionSearchKind.POSITIVE_PREDICTION, "Rear"),
            [],
        ),
    ],
    ids=[
        "positive",
        "negative",
        "all-behaviors",
        "none-class",
        "probability-range",
        "no-prediction-frame",
        "min-frames",
        "not-a-class",
    ],
)
def test_multiclass_prediction_search(
    query: PredictionBehaviorSearchQuery,
    expected: list[tuple[str, int, int, tuple[float, float, float]]],
) -> None:
    """Each behavior is searched against all the other classes, with its own probability."""
    hits = search_behaviors(_multiclass_prediction_project(), query)

    assert _hit_keys(hits) == [("video1", "0", b, start, end) for b, start, end, _ in expected]
    assert [(h.mean_probability, h.min_probability, h.max_probability) for h in hits] == [
        pytest.approx(stats) for *_, stats in expected
    ]


def test_multiclass_prediction_search_applies_the_identity_filter() -> None:
    """The identity filter works on multi-class predictions too."""
    project = _multiclass_prediction_project()
    query = PredictionBehaviorSearchQuery(PredictionSearchKind.POSITIVE_PREDICTION, "Walk")

    assert len(search_behaviors(project, query, identities=[0])) == 2
    assert search_behaviors(project, query, identities=[1]) == []


def test_multiclass_prediction_search_ignores_binary_predictions() -> None:
    """Predictions a binary classifier left in the project aren't searched."""
    project = _multiclass_prediction_project(
        predictions={("video1", "Walk"): {0: np.ones(7, dtype=np.int8)}},
        probabilities={("video1", "Walk"): {0: np.ones(7)}},
    )

    hits = search_behaviors(
        project, PredictionBehaviorSearchQuery(PredictionSearchKind.POSITIVE_PREDICTION, "Walk")
    )

    assert [(h.start_frame, h.end_frame) for h in hits] == [(0, 1), (6, 6)]


@pytest.mark.parametrize("value", [0.7, 0.9, 0.4])
def test_multiclass_probability_range_includes_its_limits(value: float) -> None:
    """A probability saved as exactly the limit is in the range, though it is a float32."""
    project = _make_project(
        videos=["video1"],
        project_settings={"behavior": {"Walk": {}}},
        classifier_mode=ClassifierMode.MULTICLASS,
        multiclass_predictions={
            "video1": (
                {0: np.array([1], dtype=np.int8)},
                {0: np.array([[1 - value, value]], dtype=np.float32)},
                {},
                ["None", "Walk"],
            )
        },
    )

    for limits in ({"prob_greater_value": value}, {"prob_less_value": value}):
        query = PredictionBehaviorSearchQuery(
            PredictionSearchKind.PROBABILITY_RANGE, "Walk", **limits
        )
        assert len(search_behaviors(project, query)) == 1


@pytest.mark.parametrize(
    "behaviors", [["Rear", "Run", "Walk"], ["Walk"]], ids=["behavior-added", "behavior-removed"]
)
def test_multiclass_predictions_for_other_behaviors_are_skipped(
    behaviors: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    """Predictions the timeline won't show, because the behaviors changed, give no hits."""
    project = _multiclass_prediction_project()
    project.settings_manager.behavior_names = behaviors

    hits = search_behaviors(
        project, PredictionBehaviorSearchQuery(PredictionSearchKind.POSITIVE_PREDICTION, "Walk")
    )

    assert hits == []
    assert "video1: its multi-class predictions were made for other behaviors" in caplog.text


def _multiclass_file_project(
    tmp_path: Path, class_names: dict[str, list[str] | None]
) -> MagicMock:
    """Return a multi-class project that reads its predictions from real prediction files.

    Args:
        tmp_path: Project directory to save the prediction files in.
        class_names: Class names to save for each video's predictions, or None to save
            them as binary predictions.
    """
    paths = ProjectPaths(tmp_path)
    paths.prediction_dir.mkdir(parents=True)
    for video, names in class_names.items():
        save(
            BehaviorPrediction(
                behavior=MULTICLASS_PREDICTION_KEY,
                predicted_class=_MULTICLASS_PREDICTIONS[np.newaxis],
                probabilities=(
                    _MULTICLASS_PROBABILITIES[np.newaxis]
                    if names is not None
                    else _MULTICLASS_PROBABILITIES[np.newaxis, :, 1]
                ),
                classifier=ClassifierMetadata("c.h5", "hash", "1.0", "2026-12-29"),
                pose_file="pose.h5",
                pose_hash="hash",
                class_names=names,
            ),
            paths.prediction_file(video),
        )
    project = _make_project(
        videos=list(class_names),
        project_settings={
            "behavior": {"Run": {}, "Walk": {}},
            "video_files": {video: {"identities": 1} for video in class_names},
        },
        classifier_mode=ClassifierMode.MULTICLASS,
    )
    project.project_paths = paths
    project.prediction_manager = PredictionManager(project)
    return project


def test_multiclass_prediction_search_reads_saved_predictions(tmp_path: Path) -> None:
    """The search uses the class order saved in each file, and skips one it can't use."""
    project = _multiclass_file_project(
        tmp_path,
        {
            "a.mp4": ["None", "Walk", "Run"],
            "b.mp4": ["None", "Run", "Walk"],
            "binary.mp4": None,
        },
    )

    hits = search_behaviors(
        project, PredictionBehaviorSearchQuery(PredictionSearchKind.POSITIVE_PREDICTION, "Walk")
    )

    assert _hit_keys(hits) == [
        ("a.mp4", "0", "Walk", 0, 1),
        ("a.mp4", "0", "Walk", 6, 6),
        ("b.mp4", "0", "Walk", 3, 4),
    ]
