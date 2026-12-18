import threading
from unittest.mock import MagicMock

import numpy as np
import pytest

from jabs.behavior_search.behavior_search_util import (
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
)


def _make_project(
    videos=None,
    annotations=None,
    predictions=None,
    probabilities=None,
    project_settings=None,
):
    """Helper to build a dummy project with video_manager and prediction_manager"""
    # VideoManager mock
    video_manager = MagicMock()
    video_manager.videos = videos or []
    video_manager.load_annotations.side_effect = (
        lambda video: annotations.get(video, None) if annotations else None
    )

    # PredictionManager mock
    prediction_manager = MagicMock()

    def load_predictions(video, behavior):
        preds = predictions.get((video, behavior), {}) if predictions else {}
        probs = probabilities.get((video, behavior), {}) if probabilities else {}
        return preds, probs, None

    prediction_manager.load_predictions.side_effect = load_predictions

    # SettingsManager mock
    settings_manager = MagicMock()
    settings_manager.project_settings = project_settings or {}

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
    """A non-numeric identity makes every identity sort as a string instead."""
    annotations = {
        "video1": {
            "labels": {
                "10": {"foo": [{"start": 0, "end": 5, "present": True}]},
                "2": {"foo": [{"start": 0, "end": 5, "present": True}]},
                "mouse": {"foo": [{"start": 0, "end": 5, "present": True}]},
            }
        }
    }
    project = _make_project(videos=["video1"], annotations=annotations)
    query = LabelBehaviorSearchQuery(behavior_label="foo", positive=True)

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
