from uuid import UUID

import pytest
from intervaltree import Interval

from jabs.io.labels import TimelineAnnotation, from_v1
from jabs.project.timeline_annotations import (
    MAX_TAG_LEN,
    TimelineAnnotations,
    _frame_range_valid,
    extract_hashtags,
    is_valid_tag,
    iter_searchable_annotations,
    new_annotation_id,
)


def identity_index_to_display(idx: int) -> str:
    """Dummy mapping function."""
    return f"ID-{idx}"


def test_add_and_len_and_getitem():
    """Basic add, len, getitem functionality."""
    ta = TimelineAnnotations()
    ta.add_annotation(
        TimelineAnnotations.Annotation(
            start=10,
            end=20,
            tag="foo",
            color="#abcdef",
            description="d1",
            identity_index=1,
            display_identity="ID-1",
        )
    )
    ta.add_annotation(TimelineAnnotations.Annotation(start=30, end=40, tag="bar", color="#123456"))

    # len should be number of intervals
    assert len(ta) == 2

    # getitem pass-through should return set of Interval
    result = ta[
        10:21
    ]  # Annotation class is inclusive of end, but IntervalTree is exclusive so add 1
    assert isinstance(result, set)
    assert any(isinstance(iv, Interval) and iv.begin == 10 and iv.end == 21 for iv in result)


def test_find_and_exists_and_remove():
    """Test find, exists, and remove by exact key."""
    ta = TimelineAnnotations()
    # Add two overlapping intervals with different tags/identity
    ta.add_annotation(
        TimelineAnnotations.Annotation(
            start=0, end=5, tag="tag1", color="#000000", identity_index=None
        )
    )
    ta.add_annotation(
        TimelineAnnotations.Annotation(
            start=0, end=5, tag="tag1", color="#111111", identity_index=2
        )
    )

    # find by exact key should return correct count
    matches_none = ta.find_matching_intervals(start=0, end=5, tag="tag1", identity_index=None)
    matches_id2 = ta.find_matching_intervals(start=0, end=5, tag="tag1", identity_index=2)
    assert len(matches_none) == 1
    assert len(matches_id2) == 1

    # exists
    assert ta.annotation_exists(start=0, end=5, tag="tag1", identity_index=None)
    assert ta.annotation_exists(start=0, end=5, tag="tag1", identity_index=2)
    assert not ta.annotation_exists(start=0, end=5, tag="tag2", identity_index=None)

    # remove by key should only remove that one
    removed = ta.remove_annotation_by_key(start=0, end=5, tag="tag1", identity_index=None)
    assert removed == 1
    assert len(ta) == 1
    assert not ta.annotation_exists(start=0, end=5, tag="tag1", identity_index=None)
    assert ta.annotation_exists(start=0, end=5, tag="tag1", identity_index=2)


def test_serialize_roundtrip_basic():
    """Test serialize and load roundtrip with basic required fields."""
    ta = TimelineAnnotations()
    ta.add_annotation(
        TimelineAnnotations.Annotation(
            start=5, end=7, tag="tag1", color="#aaaaaa", description="desc"
        )
    )

    data = ta.serialize()
    # Expected one dict with inclusive end
    assert isinstance(data, list)
    assert len(data) == 1
    entry = data[0]
    assert entry["start"] == 5
    assert entry["end"] == 7
    assert entry["tag"] == "tag1"
    assert entry["color"] == "#aaaaaa"
    assert entry["description"] == "desc"

    # Now load from data should rebuild an equivalent tree
    rebuilt = TimelineAnnotations.load(data)
    assert len(rebuilt) == 1
    # using same inclusive selection to hit the interval
    assert rebuilt.annotation_exists(start=5, end=7, tag="tag1", identity_index=None)


def test_load_with_pose_mapping_and_optional_fields():
    """Test load with optional fields and pose identity mapping."""
    data = [
        {"start": 1, "end": 3, "tag": "tag1", "color": "#ff0000", "identity": 4},
        {"start": 10, "end": 10, "tag": "tag2", "color": "#00ff00", "description": "chair"},
    ]
    rebuilt = TimelineAnnotations.load(data, id_index_to_display=identity_index_to_display)
    assert len(rebuilt) == 2

    # Check that identity/display_identity are stored
    intervals = list(rebuilt._tree)
    stored = [iv.data for iv in intervals]
    run = next(x for x in stored if x["tag"] == "tag1")
    sit = next(x for x in stored if x["tag"] == "tag2")
    assert run["identity"] == 4
    assert run["display_identity"] == "ID-4"
    assert "description" in sit and sit["description"] == "chair"


def test_load_skips_invalid_entries():
    """Test that load skips entries with missing required fields or invalid tags."""
    # Missing required fields
    data = [
        {"start": 0, "end": 1, "color": "#fff"},  # missing tag
        {"start": 0, "tag": "x", "color": "#fff"},  # missing end
        {"end": 1, "tag": "x", "color": "#fff"},  # missing start
    ]
    rebuilt = TimelineAnnotations.load(data)
    assert len(rebuilt) == 0

    # Invalid tag characters should be skipped
    data2 = [
        {"start": 0, "end": 1, "tag": "bad tag!", "color": "#fff"},
        {"start": 0, "end": 1, "tag": "good_tag-1", "color": "#fff"},
    ]
    rebuilt2 = TimelineAnnotations.load(data2)
    assert len(rebuilt2) == 1
    assert rebuilt2.annotation_exists(start=0, end=1, tag="good_tag-1", identity_index=None)


def test_load_stores_same_payload_as_add_annotation():
    """load() and add_annotation() must produce identical interval payloads."""
    loaded = TimelineAnnotations.load(
        [
            {
                "start": 5,
                "end": 9,
                "tag": "tag1",
                "color": "#abcdef",
                "description": "desc",
                "identity": 3,
            }
        ],
        id_index_to_display=identity_index_to_display,
    )
    added = TimelineAnnotations()
    added.add_annotation(
        TimelineAnnotations.Annotation(
            start=5,
            end=9,
            tag="tag1",
            color="#abcdef",
            description="desc",
            identity_index=3,
            display_identity="ID-3",
        )
    )

    assert sorted(loaded._tree) == sorted(added._tree)


def test_load_continues_after_skipping_invalid_entry():
    """A skipped entry must not stop the remaining entries from loading."""
    data = [
        {"start": 0, "end": 1, "color": "#fff"},  # missing tag, skipped
        {"start": 2, "end": 3, "tag": "ok_one", "color": "#fff"},
        {"start": 4, "end": 5, "tag": "bad tag!", "color": "#fff"},  # invalid tag, skipped
        {"start": 6, "end": 7, "tag": "ok_two", "color": "#fff"},
    ]
    rebuilt = TimelineAnnotations.load(data)

    assert len(rebuilt) == 2
    assert rebuilt.annotation_exists(start=2, end=3, tag="ok_one", identity_index=None)
    assert rebuilt.annotation_exists(start=6, end=7, tag="ok_two", identity_index=None)


def test_load_without_display_mapping_stringifies_identity():
    """Without a mapping function the identity index is stored as a string."""
    rebuilt = TimelineAnnotations.load(
        [{"start": 0, "end": 1, "tag": "tag1", "color": "#fff", "identity": 7}]
    )
    (interval,) = list(rebuilt._tree)
    assert interval.data["identity"] == 7
    assert interval.data["display_identity"] == "7"


def test_load_warns_on_skipped_entry(caplog):
    """Skipped entries are reported through the module logger, not stdout/stderr."""
    with caplog.at_level("WARNING", logger="jabs.project.timeline_annotations"):
        TimelineAnnotations.load([{"start": 0, "end": 1, "tag": "bad tag!", "color": "#fff"}])

    assert any("Skipping annotation" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (0, 0, True),
        (5, 9, True),
        (-3, -1, True),
        (9, 5, False),
        (0, -1, False),
        (0.5, 2, False),
        ("0", 2, False),
        (0, None, False),
        (False, True, False),
    ],
    ids=[
        "single-frame",
        "ascending",
        "negative-ascending",
        "reversed",
        "end-one-before-start",
        "float-start",
        "string-start",
        "none-end",
        "bool-endpoints",
    ],
)
def test_frame_range_valid(start, end, expected: bool) -> None:
    """_frame_range_valid() accepts exactly the ranges an interval can be built from."""
    assert _frame_range_valid(start, end) is expected


@pytest.mark.parametrize(
    ("start", "end"),
    [(9, 5), (0, -1), (0.5, 2), ("0", 2), (0, None)],
    ids=["reversed", "end-one-before-start", "float-start", "string-start", "none-end"],
)
def test_load_skips_unusable_frame_range(start, end) -> None:
    """An entry whose frame range cannot form an interval is skipped, not raised."""
    rebuilt = TimelineAnnotations.load(
        [{"start": start, "end": end, "tag": "tag1", "color": "#fff"}]
    )
    assert len(rebuilt) == 0


def test_load_continues_after_unusable_frame_range(caplog) -> None:
    """A bad frame range must not stop the surrounding entries from loading."""
    data = [
        {"start": 2, "end": 3, "tag": "ok_one", "color": "#fff"},
        {"start": 50, "end": 10, "tag": "reversed", "color": "#fff"},  # skipped
        {"start": 6, "end": 7, "tag": "ok_two", "color": "#fff"},
    ]
    with caplog.at_level("WARNING", logger="jabs.project.timeline_annotations"):
        rebuilt = TimelineAnnotations.load(data)

    assert len(rebuilt) == 2
    assert rebuilt.annotation_exists(start=2, end=3, tag="ok_one", identity_index=None)
    assert rebuilt.annotation_exists(start=6, end=7, tag="ok_two", identity_index=None)
    assert any("skipping annotation" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("a", True),
        ("good_tag-1", True),
        ("a" * MAX_TAG_LEN, True),
        ("", False),
        ("a" * (MAX_TAG_LEN + 1), False),
        ("bad tag!", False),
        ("tab\there", False),
    ],
    ids=[
        "single-char",
        "underscore-and-hyphen",
        "max-length",
        "empty",
        "too-long",
        "space-and-punctuation",
        "whitespace",
    ],
)
def test_is_valid_tag(tag: str, expected: bool) -> None:
    """is_valid_tag() accepts exactly the tags the rule allows."""
    assert is_valid_tag(tag) is expected


@pytest.mark.parametrize(
    "tag",
    ["", "a" * (MAX_TAG_LEN + 1), "bad tag!"],
    ids=["empty", "too-long", "space-and-punctuation"],
)
def test_load_skips_tags_is_valid_tag_rejects(tag: str) -> None:
    """Every tag is_valid_tag() rejects is also dropped by load()."""
    assert not is_valid_tag(tag)
    assert (
        len(TimelineAnnotations.load([{"start": 0, "end": 0, "tag": tag, "color": "#000"}])) == 0
    )


def test_new_annotation_id_returns_distinct_uuid4s() -> None:
    """new_annotation_id() generates valid, distinct UUIDv4 strings."""
    first = new_annotation_id()
    second = new_annotation_id()
    assert first != second
    assert UUID(first).version == 4
    assert UUID(second).version == 4


def test_id_roundtrip_lookup_and_remove_distinct_same_span() -> None:
    """Distinct IDs on the exact same span coexist and remove independently."""
    data = [
        {
            "id": "ann-1",
            "start": 10,
            "end": 20,
            "tag": "shake",
            "color": "#112233",
            "description": "first note",
            "identity": 1,
        },
        {
            "id": "ann-2",
            "start": 10,
            "end": 20,
            "tag": "shake",
            "color": "#112233",
            "description": "second note",
            "identity": 1,
        },
    ]
    ta = TimelineAnnotations.load(data)
    assert len(ta) == 2
    assert ta.annotation_exists(
        start=10, end=20, tag="shake", identity_index=1, annotation_id="ann-1"
    )
    assert ta.annotation_exists(
        start=10, end=20, tag="shake", identity_index=1, annotation_id="ann-2"
    )
    assert not ta.annotation_exists(
        start=10, end=20, tag="shake", identity_index=1, annotation_id="ann-3"
    )
    assert len(ta.find_by_id("ann-1")) == 1
    assert ta.remove_annotation_by_id("ann-1") == 1
    assert len(ta) == 1
    assert len(ta.find_by_id("ann-1")) == 0
    assert len(ta.find_by_id("ann-2")) == 1

    serialized = ta.serialize()
    assert len(serialized) == 1
    assert serialized[0]["id"] == "ann-2"
    assert serialized[0]["description"] == "second note"


def test_load_ignores_malformed_id_with_warning(caplog) -> None:
    """Malformed or empty annotation IDs are ignored with a warning rather than crashing."""
    with caplog.at_level("WARNING", logger="jabs.project.timeline_annotations"):
        ta = TimelineAnnotations.load(
            [
                {"start": 1, "end": 2, "tag": "note", "color": "#fff", "id": 123},
                {"start": 3, "end": 4, "tag": "note", "color": "#fff", "id": "   "},
                {"start": 5, "end": 6, "tag": "note", "color": "#fff"},
            ]
        )
    assert len(ta) == 3
    serialized = sorted(ta.serialize(), key=lambda d: d["start"])
    assert all("id" not in entry for entry in serialized)
    assert sum("Ignoring invalid annotation id" in r.getMessage() for r in caplog.records) == 2


def test_load_skips_non_dict_entries(caplog) -> None:
    """Non-dict entries in annotation JSON arrays are skipped with a warning."""
    with caplog.at_level("WARNING", logger="jabs.project.timeline_annotations"):
        ta = TimelineAnnotations.load(
            ["bad", {"start": 0, "end": 1, "tag": "ok", "color": "#000"}]
        )
    assert len(ta) == 1
    assert any("must be a dict" in r.getMessage() for r in caplog.records)


def test_unknown_fields_roundtrip_and_isolation() -> None:
    """Unknown serialized fields survive load/serialize without clobbering core keys."""
    source_meta = {"nested": [1, 2], "reviewer": "alice"}
    entry = {
        "id": "uuid-1",
        "start": 5,
        "end": 8,
        "tag": "qc",
        "color": "#445566",
        "author": "vkumar",
        "created_at": "2026-12-14T12:00:00Z",
        "custom_meta": source_meta,
    }
    ta = TimelineAnnotations.load([entry])
    source_meta["nested"].append(999)

    out = ta.serialize()
    assert out == [
        {
            "id": "uuid-1",
            "start": 5,
            "end": 8,
            "tag": "qc",
            "color": "#445566",
            "author": "vkumar",
            "created_at": "2026-12-14T12:00:00Z",
            "custom_meta": {"nested": [1, 2], "reviewer": "alice"},
        }
    ]
    out[0]["custom_meta"]["nested"].append(888)
    assert ta.serialize()[0]["custom_meta"] == {"nested": [1, 2], "reviewer": "alice"}

    # Core keys inside extras cannot overwrite canonical Annotation fields.
    ta2 = TimelineAnnotations()
    ta2.add_annotation(
        TimelineAnnotations.Annotation(
            start=1,
            end=2,
            tag="real_tag",
            color="#111111",
            id="real-id",
            extras={"start": 999, "tag": "spoof", "extra_flag": True},
        )
    )
    assert ta2.serialize() == [
        {
            "start": 1,
            "end": 2,
            "tag": "real_tag",
            "color": "#111111",
            "id": "real-id",
            "extra_flag": True,
        }
    ]


def test_iter_annotations_matches_serialized_records() -> None:
    """iter_annotations() yields typed copies matching loaded fields and extras."""
    ta = TimelineAnnotations.load(
        [
            {
                "id": "u-1",
                "start": 4,
                "end": 9,
                "tag": "shake",
                "color": "#abcdef",
                "description": "#shake wobble",
                "identity": 2,
                "author": "vkumar",
            }
        ],
        id_index_to_display=identity_index_to_display,
    )
    anns = list(ta.iter_annotations())
    assert len(anns) == 1
    ann = anns[0]
    assert ann.id == "u-1"
    assert ann.start == 4
    assert ann.end == 9
    assert ann.tag == "shake"
    assert ann.display_identity == "ID-2"
    assert ann.extras == {"author": "vkumar"}


def test_merge_id_and_legacy_dedup_semantics() -> None:
    """merge() deduplicates by ID or legacy key and keeps destination on conflicts."""
    dest = TimelineAnnotations.load(
        [
            {
                "id": "id-shared",
                "start": 10,
                "end": 12,
                "tag": "tag1",
                "color": "#111111",
                "description": "dest version",
                "author": "dest_user",
            },
            {
                "start": 20,
                "end": 25,
                "tag": "LegacyTag",
                "color": "#222222",
                "description": "dest legacy",
                "identity": 0,
            },
        ]
    )
    src = TimelineAnnotations.load(
        [
            {
                "id": "id-shared",
                "start": 10,
                "end": 15,
                "tag": "tag1",
                "color": "#999999",
                "description": "src conflict should lose",
            },
            {
                "id": "id-new-same-span",
                "start": 10,
                "end": 12,
                "tag": "tag1",
                "color": "#333333",
                "description": "distinct ID on same span survives",
                "custom": {"score": 0.9},
            },
            {
                "start": 20,
                "end": 25,
                "tag": "legacytag",
                "color": "#444444",
                "description": "legacy case-insensitive duplicate loses",
                "identity": 0,
            },
            {
                "start": 30,
                "end": 32,
                "tag": "legacytag",
                "color": "#555555",
                "description": "distinct span legacy survives",
                "identity": 0,
            },
        ]
    )

    dest.merge(src)
    # Merging into self is a safe no-op.
    dest.merge(dest)

    by_desc = {entry["description"]: entry for entry in dest.serialize()}
    assert set(by_desc) == {
        "dest version",
        "dest legacy",
        "distinct ID on same span survives",
        "distinct span legacy survives",
    }
    assert by_desc["dest version"]["author"] == "dest_user"
    assert by_desc["distinct ID on same span survives"]["custom"] == {"score": 0.9}


@pytest.mark.parametrize("raw_val", [True, -1, 1.5, "abc"], ids=["bool", "neg", "float", "text"])
def test_invalid_identity_round_trips_unchanged(raw_val: object) -> None:
    """An identity load() can't parse is saved back as it was read, not as raw_identity."""
    entry = {"start": 1, "end": 2, "tag": "t", "color": "#000", "identity": raw_val}
    assert TimelineAnnotations.load([dict(entry)]).serialize() == [entry]


def test_valid_identity_replaces_a_kept_raw_identity() -> None:
    """Once an annotation has a valid identity, the raw value it was loaded with is not saved."""
    ta = TimelineAnnotations()
    ta.add_annotation(
        TimelineAnnotations.Annotation(
            start=1,
            end=2,
            tag="t",
            color="#000",
            identity_index=3,
            display_identity="3",
            extras={"raw_identity": "abc", "author": "x"},
        )
    )
    assert ta.serialize() == [
        {"start": 1, "end": 2, "tag": "t", "color": "#000", "identity": 3, "author": "x"}
    ]


def test_load_normalizes_string_identity_and_strips_reserved_display_fields(caplog) -> None:
    """load() normalizes string identities, keeps invalid ones as video-level, and strips reserved keys."""
    with caplog.at_level("WARNING", logger="jabs.project.timeline_annotations"):
        ta = TimelineAnnotations.load(
            [
                {"start": 1, "end": 2, "tag": "t_bool", "color": "#000", "identity": True},
                {"start": 1, "end": 2, "tag": "t_neg", "color": "#000", "identity": -1},
                {"start": 1, "end": 2, "tag": "t_float", "color": "#000", "identity": 1.5},
                {"start": 1, "end": 2, "tag": "t_badstr", "color": "#000", "identity": "abc"},
                {"start": 1, "end": 2, "tag": "str_id", "color": "#222", "identity": "2"},
                {
                    "start": 3,
                    "end": 4,
                    "tag": "ok",
                    "color": "#111",
                    "identity": 0,
                    "display_identity": "STALE",
                    "extras": {"nested": True},
                    "author": "vkumar",
                },
            ]
        )
    assert len(ta) == 6
    assert sum("Invalid annotation identity" in r.getMessage() for r in caplog.records) == 4
    anns_by_tag = {ann.tag: ann for ann in ta.iter_annotations()}
    assert anns_by_tag["str_id"].identity_index == 2
    assert anns_by_tag["str_id"].display_identity == "2"

    for tag_name, raw_val in [
        ("t_bool", True),
        ("t_neg", -1),
        ("t_float", 1.5),
        ("t_badstr", "abc"),
    ]:
        assert anns_by_tag[tag_name].identity_index is None
        assert anns_by_tag[tag_name].display_identity is None
        assert anns_by_tag[tag_name].extras == {"raw_identity": raw_val}

    ok_entry = next(e for e in ta.serialize() if e["tag"] == "ok")
    assert ok_entry == {
        "start": 3,
        "end": 4,
        "tag": "ok",
        "color": "#111",
        "identity": 0,
        "author": "vkumar",
    }


def test_add_annotation_keeps_five_key_payload_when_id_blank_or_extras_empty() -> None:
    """Blank IDs and core-only extras produce the exact canonical 5-key payload."""
    ta = TimelineAnnotations()
    ta.add_annotation(
        TimelineAnnotations.Annotation(
            start=1,
            end=2,
            tag="note",
            color="#000",
            id="   ",
            extras={"start": 99, "id": "spoof", "display_identity": "bad"},
        )
    )
    (iv,) = list(ta._tree)
    assert iv.data == {
        "tag": "note",
        "color": "#000",
        "description": None,
        "identity": None,
        "display_identity": None,
    }
    assert ta.annotation_exists(
        start=1, end=2, tag="note", identity_index=None, annotation_id="   "
    )


def test_merge_deterministic_with_mixed_id_and_legacy_same_span() -> None:
    """merge() stays deterministic when source has both ID'd and legacy entries on one span."""
    src_a = TimelineAnnotations()
    src_a.add_annotation(
        TimelineAnnotations.Annotation(
            start=5, end=8, tag="shake", color="#111", description="legacy"
        )
    )
    src_a.add_annotation(
        TimelineAnnotations.Annotation(
            start=5, end=8, tag="shake", color="#111", description="with-id", id="u-1"
        )
    )

    dest = TimelineAnnotations()
    dest.merge(src_a)
    # ID'd entry is processed first, then legacy finds existing match on (5, 8, shake, None),
    # yielding a single deterministic result regardless of tree insertion order.
    assert [entry["description"] for entry in dest.serialize()] == ["with-id"]


def test_merge_dedupes_legacy_and_identified_entries_symmetrically() -> None:
    """Legacy and ID'd matches dedup symmetrically, while distinct IDs coexist."""
    # Direction 1: legacy destination + ID'd source -> deduped to 1 (destination wins).
    legacy_dest = TimelineAnnotations.load(
        [{"start": 10, "end": 12, "tag": "shake", "color": "#111", "description": "dest legacy"}]
    )
    id_src = TimelineAnnotations.load(
        [
            {
                "id": "u-1",
                "start": 10,
                "end": 12,
                "tag": "shake",
                "color": "#222",
                "description": "src with id",
            }
        ]
    )
    legacy_dest.merge(id_src)
    assert [e["description"] for e in legacy_dest.serialize()] == ["dest legacy"]

    # Direction 2: ID'd destination + legacy source -> deduped to 1 (destination wins).
    id_dest = TimelineAnnotations.load(
        [
            {
                "id": "u-1",
                "start": 10,
                "end": 12,
                "tag": "shake",
                "color": "#222",
                "description": "dest with id",
            }
        ]
    )
    legacy_src = TimelineAnnotations.load(
        [{"start": 10, "end": 12, "tag": "shake", "color": "#111", "description": "src legacy"}]
    )
    id_dest.merge(legacy_src)
    assert [e["description"] for e in id_dest.serialize()] == ["dest with id"]

    # Distinct IDs on the same span coexist.
    other_id_src = TimelineAnnotations.load(
        [
            {
                "id": "u-2",
                "start": 10,
                "end": 12,
                "tag": "shake",
                "color": "#333",
                "description": "src distinct id",
            }
        ]
    )
    id_dest.merge(other_id_src)
    by_id = {e["id"]: e for e in id_dest.serialize()}
    assert set(by_id) == {"u-1", "u-2"}


def test_duplicate_ids_reminted_on_load_and_add_annotation(caplog) -> None:
    """Duplicate annotation IDs are re-minted so every interval has a unique ID."""
    with caplog.at_level("WARNING", logger="jabs.project.timeline_annotations"):
        ta = TimelineAnnotations.load(
            [
                {
                    "id": "dup-id",
                    "start": 1,
                    "end": 3,
                    "tag": "shake",
                    "color": "#111",
                    "description": "first",
                },
                {
                    "id": "dup-id",
                    "start": 5,
                    "end": 7,
                    "tag": "shake",
                    "color": "#222",
                    "description": "second",
                },
            ]
        )
        ta.add_annotation(
            TimelineAnnotations.Annotation(
                start=10,
                end=12,
                tag="shake",
                color="#333",
                description="third",
                id="dup-id",
            )
        )

    assert len(ta) == 3
    entries = {e["description"]: e for e in ta.serialize()}
    assert entries["first"]["id"] == "dup-id"
    assert entries["second"]["id"] != "dup-id"
    assert entries["third"]["id"] != "dup-id"
    assert entries["second"]["id"] != entries["third"]["id"]
    assert UUID(entries["second"]["id"]).version == 4
    assert UUID(entries["third"]["id"]).version == 4
    assert sum("Duplicate annotation id" in r.getMessage() for r in caplog.records) == 2

    # Deleting the original ID leaves both re-minted entries untouched.
    assert ta.remove_annotation_by_id("dup-id") == 1
    assert len(ta) == 2


def test_legacy_only_matching_and_removal_leaves_identified_sibling() -> None:
    """legacy_only=True ignores intervals that carry an id."""
    ta = TimelineAnnotations.load(
        [
            {
                "id": "u-1",
                "start": 10,
                "end": 12,
                "tag": "shake",
                "color": "#111",
                "description": "identified",
            },
            {
                "start": 10,
                "end": 12,
                "tag": "shake",
                "color": "#222",
                "description": "legacy",
            },
        ]
    )
    all_matches = ta.find_matching_intervals(start=10, end=12, tag="shake", identity_index=None)
    legacy_matches = ta.find_matching_intervals(
        start=10, end=12, tag="shake", identity_index=None, legacy_only=True
    )
    assert len(all_matches) == 2
    assert len(legacy_matches) == 1
    assert (legacy_matches[0].data or {}).get("id") is None

    removed = ta.remove_annotation_by_key(
        start=10, end=12, tag="shake", identity_index=None, legacy_only=True
    )
    assert removed == 1
    assert [e.get("id") for e in ta.serialize()] == ["u-1"]


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        (None, ()),
        ("", ()),
        ("Plain comment without hash token", ()),
        ("#Shake mouse looks #SICK and #shake", ("shake", "sick")),
        (
            "(#shake, #sick; [#exemplar] {#wds} #fp!)",
            ("shake", "sick", "exemplar", "wds", "fp"),
        ),
        ("Quoted \"#shake\" and '#sick' tags", ("shake", "sick")),
        ("mouse #sick- maybe #a-b #done-- #---", ("sick", "a-b", "done")),
        ("#cafe\u0301 #caf\u00e9 #m\u00fcller #na\u00efve #mouse\u00b2 #real_tag", ("real_tag",)),
        ("Mouse #2 bout #10 #1-2 had #2a_check", ("2a_check",)),
        (
            "see https://example.com/#section https://example.com/docs#anchor foo#bar #real_tag",
            ("real_tag",),
        ),
        (f"#{'a' * MAX_TAG_LEN}", ("a" * MAX_TAG_LEN,)),
        (f"#{'a' * MAX_TAG_LEN}- maybe", ("a" * MAX_TAG_LEN,)),
        (f"#{'a' * (MAX_TAG_LEN + 1)}", ()),
        (f"#{'a' * MAX_TAG_LEN}-extra", ()),
    ],
    ids=[
        "none",
        "empty",
        "no-hash",
        "case-insensitive-dedup",
        "punctuation-delimiters",
        "quoted-delimiters",
        "trailing-hyphens-stripped",
        "non-ascii-words-not-sliced",
        "prose-numbers-ignored",
        "url-and-midword-ignored",
        "max-length-accepted",
        "max-length-with-trailing-hyphen-accepted",
        "over-max-length-rejected",
        "over-max-length-hyphen-not-truncated",
    ],
)
def test_extract_hashtags(description: str | None, expected: tuple[str, ...]) -> None:
    """extract_hashtags() normalizes valid inline #hashtags without false prose/URL matches."""
    assert extract_hashtags(description) == expected


def test_load_extracts_hashtags_without_serializing_duplicate_field() -> None:
    """load() populates Annotation.hashtags from description without adding a hashtags key on save."""
    raw = [
        {
            "id": "u-hash-1",
            "start": 12,
            "end": 18,
            "tag": "note",
            "color": "#123456",
            "description": "#Shake head tremor, mouse looks #Sick",
            "identity": 1,
        }
    ]
    ta = TimelineAnnotations.load(raw)
    (ann,) = list(ta.iter_annotations())
    assert ann.hashtags == ("shake", "sick")
    assert ann.extras is None

    serialized = ta.serialize()
    assert len(serialized) == 1
    assert "hashtags" not in serialized[0]
    assert serialized[0]["description"] == "#Shake head tremor, mouse looks #Sick"


def test_load_preserves_explicit_hashtags_list_in_extras_on_roundtrip() -> None:
    """An explicit hashtags list from external tools or BALE is preserved on save and loaded."""
    raw = [
        {
            "id": "u-hash-bale",
            "start": 12,
            "end": 18,
            "tag": "note",
            "color": "#123456",
            "description": "Check posture #Shake",
            "identity": 1,
            "hashtags": ["s1_huddle_sleep_fp"],
        }
    ]
    ta = TimelineAnnotations.load(raw)
    (ann,) = list(ta.iter_annotations())
    assert ann.hashtags == ("s1_huddle_sleep_fp", "shake")
    assert ann.extras == {"hashtags": ["s1_huddle_sleep_fp"]}

    serialized = ta.serialize()
    assert len(serialized) == 1
    assert serialized[0]["hashtags"] == ["s1_huddle_sleep_fp"]
    assert serialized[0]["description"] == "Check posture #Shake"


def test_iter_searchable_annotations_validates_and_normalizes_entries() -> None:
    """iter_searchable_annotations() deduplicates tags, explicit hashtags, and filters malformed records."""
    doc = {
        "file": "video.mp4",
        "num_frames": 100,
        "annotations": [
            "not-a-dict",
            {"start": 20, "end": 10, "tag": "reversed", "color": "#000000"},
            {"start": True, "end": 5, "tag": "bool_start", "color": "#000000"},
            {
                "start": 1,
                "end": 2,
                "tag": "bad tag!",
                "color": "#000000",
                "description": "#orphan",
            },
            {
                "start": 5,
                "end": 10,
                "tag": "Shake",
                "color": "#000000",
                "description": "#shake mouse is #Sick",
                "identity": "2",
            },
            {
                "start": 15,
                "end": 15,
                "tag": "40",
                "color": "#000000",
                "description": "Mouse #2 explicit numeric tag",
                "identity": "unparseable",
            },
            {
                "start": 20,
                "end": 30,
                "tag": "note",
                "color": "#000000",
                "hashtags": ["s7_cross_study_extreme", "#Shake", "bad tag!"],
                "description": "Cross study clip #shake",
            },
        ],
    }
    document, _report = from_v1(doc)
    records = list(iter_searchable_annotations(document.annotations()))
    assert len(records) == 3

    first, second, third = records
    assert first.start == 5
    assert first.end == 10
    assert first.identity == "2"
    assert first.display_tags == ("Shake", "sick")
    assert first.normalized_tags == ("shake", "sick")

    assert second.start == 15
    assert second.end == 15
    assert second.identity is None
    assert second.display_tags == ("40",)
    assert second.normalized_tags == ("40",)

    assert third.start == 20
    assert third.end == 30
    assert third.identity is None
    assert third.display_tags == ("note", "s7_cross_study_extreme", "shake")
    assert third.normalized_tags == ("note", "s7_cross_study_extreme", "shake")


def test_iter_searchable_annotations_skips_tags_jabs_does_not_accept() -> None:
    """A tag format 2 can hold but JABS would not accept, such as one with a space, is skipped."""
    annotations = [
        TimelineAnnotation(id="a", start=0, end=4, tag="bad tag!", color="#000000"),
        TimelineAnnotation(id="b", start=5, end=9, tag="ok", color="#000000", identity=3),
    ]

    records = list(iter_searchable_annotations(annotations))

    assert [(r.start, r.end, r.identity, r.display_tags) for r in records] == [
        (5, 9, "3", ("ok",))
    ]
