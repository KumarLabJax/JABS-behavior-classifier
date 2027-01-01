"""Tests for the canonical JSON Lines codec: round trips, canonical form and validation."""

from __future__ import annotations

import itertools
import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from jabs.io.labels import (
    LABEL_FILE_SUFFIX,
    Editor,
    LabelDocument,
    LabelFormatError,
    LabelValue,
    TimelineAnnotation,
    content_hash,
    decode_jsonl,
    encode_jsonl,
    from_v1,
    is_format_2,
    read_labels,
    write_labels,
)

B = LabelValue.BEHAVIOR
NB = LabelValue.NOT_BEHAVIOR

# behavior names chosen so that code point order differs from case-folded or locale order
BEHAVIORS = ["grooming", "Grooming", "rearing", "None", "élan", "z_walk", "日本", "a b"]
USERS = ["alice", "bob", "Glen Beane", "ünï"]
AGENTS = ["claude-code/claude-opus-5-5", "jabs-mcp/x", "bot@1"]
HEADER_KEY_ORDER = ["jabs_labels", "video", "num_frames", "pose", "migrated_from", "editors"]
RUN_KEY_ORDER = [
    "behavior",
    "identity",
    "start",
    "end",
    "present",
    "cleared",
    "editor",
    "agent",
    "proposed_by",
    "legacy",
]
ANNOTATION_KEY_ORDER = [
    "annotation",
    "start",
    "end",
    "identity",
    "tag",
    "color",
    "description",
    "extras",
    "editor",
    "agent",
    "proposed_by",
    "legacy",
]
HEADER = '{"jabs_labels":2,"video":"v.mp4","num_frames":100}'


# ---- random documents ----------------------------------------------------------------


def _random_editor(rng: np.random.Generator) -> Editor:
    """Return a random person or agent writer."""
    user = USERS[int(rng.integers(len(USERS)))]
    if rng.random() < 0.4:
        return Editor.agent_for(agent=AGENTS[int(rng.integers(len(AGENTS)))], user=user)
    return Editor(user)


def _random_extras(rng: np.random.Generator) -> dict[str, Any] | None:
    """Return random extras with unsorted keys at several levels, or None."""
    if rng.random() < 0.5:
        return None
    return {
        "zeta": int(rng.integers(100)),
        "alpha": {"y": [1, {"b": 2, "a": "é"}], "x": None},
        "Mu": float(rng.random()),
    }


def _random_document(seed: int) -> LabelDocument:
    """Return a document built by random edits, so that it holds every kind of record.

    Half start from a v1 conversion, for legacy runs, legacy annotations and a
    migrated_from header. Half give some editors Hub user IDs, one of them unused.
    """
    rng = np.random.default_rng(seed)
    num_frames = int(rng.integers(1, 300))
    if rng.random() < 0.5:
        blocks = {}
        for identity in range(int(rng.integers(1, 4))):
            start = int(rng.integers(0, num_frames))
            end = min(num_frames - 1, start + int(rng.integers(0, 40)))
            blocks[str(identity)] = {
                BEHAVIORS[int(rng.integers(len(BEHAVIORS)))]: [
                    {"start": start, "end": end, "present": bool(rng.random() < 0.5)}
                ]
            }
        document, _ = from_v1(
            {
                "file": "video.mp4",
                "num_frames": num_frames,
                "labeler": "gbeane" if rng.random() < 0.5 else None,
                "unfragmented_labels": blocks,
                "annotations": [{"start": 0, "end": 0, "tag": "v1-tag", "color": "#000"}],
            }
        )
    else:
        document = LabelDocument.new("video.mp4", num_frames)
    if rng.random() < 0.5:
        document.pose = "points-blake2b:" + "".join(
            "0123456789abcdef"[int(d)] for d in rng.integers(0, 16, 64)
        )
    for _ in range(int(rng.integers(0, 60))):
        behavior = BEHAVIORS[int(rng.integers(len(BEHAVIORS)))]
        identity = int(rng.integers(0, 12))
        start = int(rng.integers(0, num_frames))
        end = min(num_frames - 1, start + int(rng.integers(0, 50)))
        editor = _random_editor(rng)
        existing = list(document.runs())
        op = rng.random()
        if op < 0.55 or not existing:
            value = B if rng.random() < 0.6 else NB
            document.set_label(behavior, identity, start, end, value, editor, overwrite_human=True)
            continue
        # clear or confirm part of a label that exists, so markers and proposals are common
        run = existing[int(rng.integers(len(existing)))]
        start = int(rng.integers(run.start, run.end + 1))
        end = int(rng.integers(start, run.end + 1))
        if op < 0.8:
            document.clear(run.behavior, run.identity, start, end, editor, overwrite_human=True)
        else:
            document.confirm(run.behavior, run.identity, start, end, Editor(editor.user))
    for i in range(int(rng.integers(0, 6))):
        start = int(rng.integers(0, num_frames))
        end = min(num_frames - 1, start + int(rng.integers(0, 20)))
        document.upsert_annotation(
            TimelineAnnotation(
                id=f"ann-{int(rng.integers(0, 4))}-{i}",
                start=start,
                end=end,
                tag="tag" + str(i),
                color="#FF00" + str(i) * 2,
                identity=None if rng.random() < 0.3 else int(rng.integers(0, 12)),
                description=None if rng.random() < 0.5 else 'dé"scr\\iption\n' + str(i),
                extras=_random_extras(rng),
            ),
            _random_editor(rng),
        )
    if rng.random() < 0.5:
        for name in [*USERS, "nobody"]:
            if rng.random() < 0.7:
                document.set_editor_id(name, str(uuid.UUID(bytes=rng.bytes(16), version=4)))
    return document


def _scramble(text: str, seed: int) -> str:
    """Return a valid, non-canonical form of a canonical file.

    Body lines are shuffled, runs are split at random frames into uncoalesced pieces,
    keys are reordered, whitespace is added inside lines, and line endings are CRLF. The
    header's editors map is reversed and given an entry for a name no line uses.
    """
    rng = np.random.default_rng(seed + 1000)
    header, *body = text.splitlines()
    records: list[dict[str, Any]] = []
    for line in body:
        record = json.loads(line)
        if "behavior" in record and record["end"] > record["start"] and rng.random() < 0.7:
            cut = int(rng.integers(record["start"], record["end"]))
            records.append({**record, "end": cut})
            records.append({**record, "start": cut + 1})
        else:
            records.append(record)
    rng.shuffle(records)  # type: ignore[arg-type]
    header_record = json.loads(header)
    editors = header_record.get("editors", {})
    editors = {**dict(reversed(editors.items())), "unused": str(uuid.UUID(int=seed))}
    lines = [json.dumps({**header_record, "editors": editors})]
    for record in records:
        keys = list(record)
        rng.shuffle(keys)
        lines.append(
            json.dumps({key: record[key] for key in keys}, ensure_ascii=bool(rng.random() < 0.5))
        )
    final = "\r\n" if rng.random() < 0.5 else ""
    return "\r\n".join(lines) + final


SEEDS = list(range(60))


@pytest.mark.parametrize("seed", SEEDS)
def test_encode_decode_encode_is_identical(seed: int) -> None:
    """decode followed by encode returns a canonical file unchanged, byte for byte."""
    document = _random_document(seed)
    text = encode_jsonl(document)

    decoded = decode_jsonl(text)

    assert encode_jsonl(decoded) == text
    assert decoded.content_equals(document)


@pytest.mark.parametrize("seed", SEEDS)
def test_non_canonical_input_decodes_to_canonical(seed: int) -> None:
    """Shuffled, uncoalesced, reordered and CRLF input re-encodes in canonical form."""
    document = _random_document(seed)
    canonical = encode_jsonl(document)

    decoded = decode_jsonl(_scramble(canonical, seed))

    assert encode_jsonl(decoded) == canonical


@pytest.mark.parametrize("seed", SEEDS)
def test_canonical_form_invariants(seed: int) -> None:
    """Every encoded file follows the normative canonical form."""
    text = encode_jsonl(_random_document(seed))

    assert text.endswith("\n")
    assert "\r" not in text
    lines = text[:-1].split("\n")
    header = json.loads(lines[0])
    assert list(header)[:3] == ["jabs_labels", "video", "num_frames"]
    assert list(header) == [k for k in HEADER_KEY_ORDER if k in header]
    editors = header.get("editors")
    assert editors != {}, "an empty editors map is omitted"
    if editors is not None:
        _assert_sorted_keys(editors)
    runs: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for line in lines[1:]:
        record = json.loads(line)
        # exactly what jq -c prints: compact, non-ASCII kept, nothing extra
        assert line == json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        assert None not in record.values()
        if "behavior" in record:
            assert not annotations, "runs come before annotations"
            assert list(record) == [k for k in RUN_KEY_ORDER if k in record]
            assert ("present" in record) != ("cleared" in record)
            runs.append(record)
        else:
            assert list(record) == [k for k in ANNOTATION_KEY_ORDER if k in record]
            if "extras" in record:
                _assert_sorted_keys(record["extras"])
            annotations.append(record)
    run_keys = [(r["behavior"], r["identity"], r["start"]) for r in runs]
    assert run_keys == sorted(run_keys)
    used = {record["editor"] for record in runs + annotations}
    assert set(editors or {}) <= used, "editors lists only names the file uses"
    annotation_keys = [(a["start"], a["end"], a["annotation"]) for a in annotations]
    assert annotation_keys == sorted(annotation_keys)
    for a, b in itertools.pairwise(runs):
        same_track = (a["behavior"], a["identity"]) == (b["behavior"], b["identity"])
        if same_track and a["end"] + 1 == b["start"]:
            attribution = ("present", "cleared", "editor", "agent", "proposed_by", "legacy")
            assert any(a.get(k) != b.get(k) for k in attribution), "runs were not coalesced"


def _assert_sorted_keys(value: Any) -> None:
    """Assert that every object in a JSON value has its keys sorted by code point."""
    if isinstance(value, dict):
        assert list(value) == sorted(value)
        for item in value.values():
            _assert_sorted_keys(item)
    elif isinstance(value, list):
        for item in value:
            _assert_sorted_keys(item)


@pytest.mark.parametrize("seed", SEEDS[:20])
def test_hub_document_form_round_trips(seed: int) -> None:
    """to_dict and from_dict hold the same records as the JSONL form, losslessly."""
    document = _random_document(seed)

    data = json.loads(json.dumps(document.to_dict()))
    restored = LabelDocument.from_dict(data)

    assert encode_jsonl(restored) == encode_jsonl(document)
    lines = encode_jsonl(document).splitlines()
    assert [json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in data["runs"]] == [
        line for line in lines[1:] if line.startswith('{"behavior"')
    ]


def test_identity_sorts_as_an_integer() -> None:
    """Identity 10 comes after identity 2, as integers, not as strings."""
    document = LabelDocument.new("v.mp4", 10)
    document.set_label("g", 10, 0, 0, B, Editor("a"))
    document.set_label("g", 2, 0, 0, B, Editor("a"))

    identities = [json.loads(line)["identity"] for line in encode_jsonl(document).splitlines()[1:]]

    assert identities == [2, 10]


def test_behavior_sorts_by_code_point() -> None:
    """Behavior names compare by Unicode code point, so 'Z' sorts before 'a'."""
    document = LabelDocument.new("v.mp4", 10)
    for behavior in ["a", "Z", "é", "B"]:
        document.set_label(behavior, 0, 0, 0, B, Editor("a"))

    behaviors = [json.loads(line)["behavior"] for line in encode_jsonl(document).splitlines()[1:]]

    assert behaviors == ["B", "Z", "a", "é"]


def test_header_is_the_only_line_of_an_empty_document() -> None:
    """An empty document is a header line with a final newline."""
    assert encode_jsonl(LabelDocument.new("v.mp4", 100)) == HEADER + "\n"


def test_header_has_no_timestamp_or_saver() -> None:
    """The header changes only when the pose does."""
    document = LabelDocument.new("v.mp4", 100)
    document.pose = "points-blake2b:" + "a" * 64

    header = json.loads(encode_jsonl(document).splitlines()[0])

    assert header == {"jabs_labels": 2, "video": "v.mp4", "num_frames": 100, "pose": document.pose}


def test_cached_lines_follow_edits() -> None:
    """The per-track line cache is dropped by every edit, so output stays current."""
    document = LabelDocument.new("v.mp4", 100)
    document.set_label("g", 0, 0, 9, B, Editor("a"))
    document.set_label("h", 0, 0, 9, B, Editor("a"))
    first = encode_jsonl(document)

    document.set_label("g", 0, 5, 9, NB, Editor("b"))
    document.reassign("a", "c")
    document.rename_behavior("h", "i")
    second = encode_jsonl(document)

    assert first != second
    assert second == encode_jsonl(decode_jsonl(second))
    assert '"behavior":"i"' in second
    assert '"editor":"a"' not in second


def test_bom_and_missing_final_newline_are_accepted() -> None:
    """Readers accept a BOM and a file without a final newline."""
    text = "\ufeff" + HEADER

    assert encode_jsonl(decode_jsonl(text)) == HEADER + "\n"


def test_decode_sets_exclusive() -> None:
    """Whether a document is exclusive comes from the caller, not the file."""
    assert decode_jsonl(HEADER, exclusive=True).exclusive
    assert not decode_jsonl(HEADER).exclusive


def test_decode_reads_every_field() -> None:
    """Runs, markers, attribution and annotations are read as written."""
    text = "\n".join(
        [
            '{"jabs_labels":2,"video":"v.mp4","num_frames":100,"pose":"points-blake2b:'
            + "f" * 64
            + '","migrated_from":{"version":1,"labeler":null}}',
            '{"behavior":"g","identity":0,"start":0,"end":4,"present":true,"editor":"a","legacy":true}',
            '{"behavior":"g","identity":0,"start":5,"end":9,"present":false,"editor":"a","agent":"bot"}',
            '{"behavior":"g","identity":0,"start":10,"end":14,"present":true,"editor":"a","proposed_by":"bot"}',
            '{"behavior":"g","identity":0,"start":15,"end":19,"cleared":true,"editor":"b","agent":"bot"}',
            '{"annotation":"x","start":1,"end":2,"identity":3,"tag":"t","color":"#000","description":"d",'
            '"extras":{"k":[1]},"editor":"c","proposed_by":"bot","legacy":true}',
        ]
    )

    document = decode_jsonl(text)

    assert document.pose == "points-blake2b:" + "f" * 64
    assert document.migrated_from == {"version": 1, "labeler": None}
    runs = [(r.start, r.end, r.value, r.editor) for r in document.runs(include_cleared=True)]
    assert runs == [
        (0, 4, B, Editor("a", legacy=True)),
        (5, 9, NB, Editor("a", agent="bot")),
        (10, 14, B, Editor("a", proposed_by="bot")),
        (15, 19, LabelValue.NONE, Editor("b", agent="bot")),
    ]
    (annotation,) = document.annotations()
    assert annotation == TimelineAnnotation(
        "x", 1, 2, "t", "#000", 3, "d", {"k": [1]}, Editor("c", proposed_by="bot", legacy=True)
    )


# ---- validation -------------------------------------------------------------------------


def _run(**overrides: Any) -> str:
    """Return a run line, with keys overridden or removed (value ...)."""
    record: dict[str, Any] = {
        "behavior": "g",
        "identity": 0,
        "start": 10,
        "end": 20,
        "present": True,
        "editor": "alice",
    }
    for key, value in overrides.items():
        if value is ...:
            record.pop(key, None)
        else:
            record[key] = value
    return json.dumps(record, separators=(",", ":"))


def _annotation_line(**overrides: Any) -> str:
    """Return an annotation line, with keys overridden or removed (value ...)."""
    record: dict[str, Any] = {
        "annotation": "a1",
        "start": 1,
        "end": 2,
        "tag": "odd",
        "color": "#F00",
        "editor": "alice",
    }
    for key, value in overrides.items():
        if value is ...:
            record.pop(key, None)
        else:
            record[key] = value
    return json.dumps(record, separators=(",", ":"))


GOOD_RUN = _run(start=50, end=60)

INVALID_FILES = [
    # (id, text, line, message fragment)
    ("empty-file", "", 1, "header"),
    ("only-newline", "\n", 1, "blank"),
    ("unparseable-header", '{"jabs_labels":2,', 1, "JSON"),
    ("header-not-an-object", "[2]", 1, "header"),
    ("header-without-version", '{"video":"v.mp4","num_frames":100}', 1, "header"),
    ("run-as-first-line", _run(), 1, "header"),
    ("newer-version", '{"jabs_labels":3,"video":"v.mp4","num_frames":100}', 1, "newer"),
    ("string-version", '{"jabs_labels":"2","video":"v.mp4","num_frames":100}', 1, "integer"),
    ("float-version", '{"jabs_labels":2.0,"video":"v.mp4","num_frames":100}', 1, "integer"),
    ("version-one", '{"jabs_labels":1,"video":"v.mp4","num_frames":100}', 1, "unsupported"),
    ("header-missing-video", '{"jabs_labels":2,"num_frames":100}', 1, "video"),
    ("editors-not-an-object", HEADER[:-1] + ',"editors":["alice"]}', 1, "editors"),
    ("editors-null", HEADER[:-1] + ',"editors":null}', 1, "editors"),
    (
        "editors-invalid-name",
        HEADER[:-1] + f',"editors":{{" alice":"{uuid.UUID(int=1)}"}}}}',
        1,
        "editors",
    ),
    (
        "editors-uppercase-id",
        HEADER[:-1] + f',"editors":{{"alice":"{str(uuid.UUID(int=10)).upper()}"}}}}',
        1,
        "lowercase",
    ),
    ("editors-name-as-id", HEADER[:-1] + ',"editors":{"alice":"alice"}}', 1, "editors"),
    (
        "editors-duplicate-name",
        HEADER[:-1] + f',"editors":{{"a":"{uuid.UUID(int=1)}","a":"{uuid.UUID(int=2)}"}}}}',
        1,
        "duplicate",
    ),
    ("header-missing-frames", '{"jabs_labels":2,"video":"v.mp4"}', 1, "num_frames"),
    (
        "header-negative-frames",
        '{"jabs_labels":2,"video":"v.mp4","num_frames":-1}',
        1,
        "num_frames",
    ),
    (
        "header-float-frames",
        '{"jabs_labels":2,"video":"v.mp4","num_frames":10.0}',
        1,
        "num_frames",
    ),
    (
        "header-unknown-key",
        '{"jabs_labels":2,"video":"v.mp4","num_frames":100,"saved":1}',
        1,
        "unknown",
    ),
    (
        "header-null-pose",
        '{"jabs_labels":2,"video":"v.mp4","num_frames":100,"pose":null}',
        1,
        "pose",
    ),
    (
        "header-bad-pose",
        '{"jabs_labels":2,"video":"v.mp4","num_frames":100,"pose":"md5:abc"}',
        1,
        "pose",
    ),
    (
        "header-bad-migrated-from",
        '{"jabs_labels":2,"video":"v.mp4","num_frames":100,"migrated_from":{"version":1}}',
        1,
        "migrated_from",
    ),
    ("header-nan", '{"jabs_labels":2,"video":"v.mp4","num_frames":NaN}', 1, "JSON"),
    ("run-missing-identity", HEADER + "\n" + _run(identity=...), 2, "identity"),
    ("run-missing-start", HEADER + "\n" + GOOD_RUN + "\n" + _run(start=...), 3, "start"),
    ("run-missing-end", HEADER + "\n" + _run(end=...), 2, "end"),
    ("run-missing-editor", HEADER + "\n" + _run(editor=...), 2, "editor"),
    ("run-string-identity", HEADER + "\n" + _run(identity="0"), 2, "identity"),
    ("run-negative-identity", HEADER + "\n" + _run(identity=-1), 2, "identity"),
    ("run-float-start", HEADER + "\n" + _run(start=10.0), 2, "start"),
    ("run-bool-end", HEADER + "\n" + _run(end=True), 2, "end"),
    ("run-string-present", HEADER + "\n" + _run(present="yes"), 2, "present"),
    ("run-numeric-present", HEADER + "\n" + _run(present=1), 2, "present"),
    ("run-empty-behavior", HEADER + "\n" + _run(behavior=""), 2, "behavior"),
    ("run-marker-behavior", HEADER + "\n" + _run(behavior="\x00*"), 2, "control characters"),
    ("run-newline-behavior", HEADER + "\n" + _run(behavior="a\nb"), 2, "control characters"),
    (
        "cleared-legacy",
        HEADER + "\n" + _run(present=..., cleared=True, legacy=True),
        2,
        "cleared run cannot be legacy",
    ),
    (
        "lone-surrogate-in-description",
        HEADER + "\n" + _annotation_line(description="x\ud800"),
        2,
        "lone UTF-16 surrogate",
    ),
    (
        "lone-surrogate-in-behavior",
        HEADER + "\n" + _run().replace('"behavior":"g"', '"behavior":"\\udfff"'),
        2,
        "surrogate",
    ),
    ("run-numeric-behavior", HEADER + "\n" + _run(behavior=5), 2, "behavior"),
    ("run-numeric-editor", HEADER + "\n" + _run(editor=5), 2, "editor"),
    ("run-padded-editor", HEADER + "\n" + _run(editor=" alice"), 2, "editor"),
    ("run-invalid-agent", HEADER + "\n" + _run(agent="not an agent"), 2, "agent"),
    ("run-null-agent", HEADER + "\n" + _run(agent=None), 2, "agent"),
    ("run-invalid-proposed-by", HEADER + "\n" + _run(proposed_by="x y"), 2, "proposed_by"),
    ("run-false-legacy", HEADER + "\n" + _run(legacy=False), 2, "legacy"),
    ("run-unknown-key", HEADER + "\n" + _run(color="#F00"), 2, "unknown"),
    (
        "run-nan",
        HEADER
        + "\n"
        + '{"behavior":"g","identity":0,"start":NaN,"end":20,"present":true,"editor":"a"}',
        2,
        "JSON",
    ),
    (
        "run-infinity",
        HEADER
        + "\n"
        + '{"behavior":"g","identity":Infinity,"start":1,"end":20,"present":true,"editor":"a"}',
        2,
        "JSON",
    ),
    (
        "run-negative-infinity",
        HEADER
        + "\n"
        + '{"behavior":"g","identity":0,"start":-Infinity,"end":20,"present":true,"editor":"a"}',
        2,
        "JSON",
    ),
    (
        "run-overflowing-float",
        HEADER
        + "\n"
        + '{"behavior":"g","identity":0,"start":1e999,"end":20,"present":true,"editor":"a"}',
        2,
        "JSON",
    ),
    ("run-end-past-video", HEADER + "\n" + _run(end=100), 2, "range"),
    ("run-negative-start", HEADER + "\n" + _run(start=-1), 2, "range"),
    ("run-reversed", HEADER + "\n" + _run(start=21, end=20), 2, "range"),
    ("run-both-present-and-cleared", HEADER + "\n" + _run(cleared=True), 2, "exactly one"),
    ("run-neither-present-nor-cleared", HEADER + "\n" + _run(present=...), 2, "exactly one"),
    ("run-cleared-false", HEADER + "\n" + _run(present=..., cleared=False), 2, "cleared"),
    (
        "cleared-with-proposed-by",
        HEADER + "\n" + _run(present=..., cleared=True, proposed_by="bot"),
        2,
        "proposed_by",
    ),
    (
        "proposed-by-beside-agent",
        HEADER + "\n" + _run(agent="bot", proposed_by="bot"),
        2,
        "proposed_by",
    ),
    (
        "duplicate-key",
        HEADER
        + "\n"
        + '{"behavior":"g","identity":0,"identity":1,"start":1,"end":2,"present":true,"editor":"a"}',
        2,
        "duplicate",
    ),
    ("unrecognized-record", HEADER + "\n" + GOOD_RUN + "\n" + '{"bout":"g"}', 3, "unrecognized"),
    ("run-and-annotation", HEADER + "\n" + _run(annotation="x"), 2, "unrecognized"),
    ("array-record", HEADER + "\n" + "[1,2]", 2, "object"),
    ("string-record", HEADER + "\n" + '"run"', 2, "object"),
    ("blank-line", HEADER + "\n" + GOOD_RUN + "\n\n" + _run(), 3, "blank"),
    ("not-json-body", HEADER + "\n" + "{behavior: g}", 2, "JSON"),
    ("annotation-missing-tag", HEADER + "\n" + _annotation_line(tag=...), 2, "tag"),
    ("annotation-empty-tag", HEADER + "\n" + _annotation_line(tag=""), 2, "tag"),
    ("annotation-missing-color", HEADER + "\n" + _annotation_line(color=...), 2, "color"),
    ("annotation-numeric-color", HEADER + "\n" + _annotation_line(color=5), 2, "color"),
    ("annotation-empty-id", HEADER + "\n" + _annotation_line(annotation=""), 2, "id"),
    ("annotation-numeric-id", HEADER + "\n" + _annotation_line(annotation=5), 2, "id"),
    ("annotation-negative-identity", HEADER + "\n" + _annotation_line(identity=-2), 2, "identity"),
    ("annotation-null-identity", HEADER + "\n" + _annotation_line(identity=None), 2, "identity"),
    (
        "annotation-numeric-description",
        HEADER + "\n" + _annotation_line(description=5),
        2,
        "description",
    ),
    ("annotation-list-extras", HEADER + "\n" + _annotation_line(extras=[1]), 2, "extras"),
    ("annotation-past-video", HEADER + "\n" + _annotation_line(end=100), 2, "range"),
    ("annotation-missing-editor", HEADER + "\n" + _annotation_line(editor=...), 2, "editor"),
    ("annotation-unknown-key", HEADER + "\n" + _annotation_line(present=True), 2, "unknown"),
    (
        "annotation-nan-extras",
        HEADER
        + "\n"
        + '{"annotation":"a","start":1,"end":2,"tag":"t","color":"#0","extras":{"x":NaN},"editor":"a"}',
        2,
        "JSON",
    ),
]


@pytest.mark.parametrize(
    ("text", "line", "fragment"),
    [case[1:] for case in INVALID_FILES],
    ids=[case[0] for case in INVALID_FILES],
)
def test_invalid_files_raise_with_the_line(text: str, line: int, fragment: str) -> None:
    """Every invalid file raises LabelFormatError naming the offending line."""
    with pytest.raises(LabelFormatError) as excinfo:
        decode_jsonl(text, source="labels/v.jsonl")

    error = excinfo.value
    assert isinstance(error, ValueError)
    assert error.line == line
    assert error.source == "labels/v.jsonl"
    assert f"line {line}" in str(error)
    assert fragment.lower() in str(error).lower()


def test_overlapping_runs_report_both_lines() -> None:
    """An overlap names the line it found and the line it overlaps."""
    text = "\n".join(
        [HEADER, _run(start=0, end=5), _run(start=10, end=20), _run(start=18, end=30)]
    )

    with pytest.raises(LabelFormatError) as excinfo:
        decode_jsonl(text)

    assert excinfo.value.line == 4
    assert "line 3" in str(excinfo.value)
    assert "overlap" in str(excinfo.value)


def test_cleared_runs_count_in_the_overlap_check() -> None:
    """A marker overlapping a label of the same track is an overlap."""
    text = "\n".join(
        [HEADER, _run(start=10, end=20), _run(start=20, end=25, present=..., cleared=True)]
    )

    with pytest.raises(LabelFormatError) as excinfo:
        decode_jsonl(text)

    assert excinfo.value.line == 3
    assert "line 2" in str(excinfo.value)


def test_same_frames_on_different_tracks_are_not_an_overlap() -> None:
    """The overlap check is per track: behavior and identity."""
    text = "\n".join(
        [HEADER, _run(), _run(identity=1), _run(behavior="h"), _run(start=21, end=30)]
    )

    document = decode_jsonl(text)

    assert len(list(document.runs())) == 3


def test_duplicate_annotation_ids_report_both_lines() -> None:
    """A repeated annotation id names both lines."""
    text = "\n".join([HEADER, _annotation_line(), _annotation_line(start=5, end=6)])

    with pytest.raises(LabelFormatError) as excinfo:
        decode_jsonl(text)

    assert excinfo.value.line == 3
    assert "line 2" in str(excinfo.value)


def test_error_without_a_source_names_the_line() -> None:
    """Without a source, the message still starts with the line."""
    with pytest.raises(LabelFormatError, match="^line 2: "):
        decode_jsonl(HEADER + "\n" + _run(end=200))


def test_hub_form_validation() -> None:
    """from_dict validates like decode, with no line numbers."""
    good = {"jabs_labels": 2, "video": "v.mp4", "num_frames": 100, "runs": [], "annotations": []}

    assert LabelDocument.from_dict(good).is_empty()
    for bad in (
        {**good, "runs": [json.loads(_annotation_line())]},
        {**good, "annotations": [json.loads(_run())]},
        {**good, "runs": {}},
        {**good, "jabs_labels": 3},
        {**good, "runs": [json.loads(_run()), json.loads(_run(start=15, end=30))]},
        [1],
    ):
        with pytest.raises(LabelFormatError) as excinfo:
            LabelDocument.from_dict(bad)  # type: ignore[arg-type]
        assert excinfo.value.line is None


def test_is_format_2() -> None:
    """is_format_2 looks only at the header."""
    assert is_format_2(HEADER + "\nnot even json")
    assert is_format_2("\ufeff" + HEADER + "\r\n")
    assert not is_format_2('{"version":1,"file":"v.mp4","num_frames":10}')
    assert not is_format_2("")
    assert not is_format_2("garbage")


# ---- files ------------------------------------------------------------------------------


def test_write_then_read_labels(tmp_path: Path) -> None:
    """write_labels writes canonical bytes atomically and returns their hash."""
    document = _random_document(3)
    path = tmp_path / "labels" / ("video" + LABEL_FILE_SUFFIX)

    token = write_labels(path, document)

    data = path.read_bytes()
    assert data == encode_jsonl(document).encode("utf-8")
    assert token == content_hash(data) == content_hash(data.decode("utf-8"))
    assert [p.name for p in path.parent.iterdir()] == [path.name]
    assert read_labels(path).content_equals(document)
    assert read_labels(path, exclusive=True).exclusive


def test_write_labels_failure_leaves_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed write leaves the previous file whole and no temporary file behind."""
    path = tmp_path / "v.jsonl"
    write_labels(path, LabelDocument.new("v.mp4", 10))
    before = path.read_bytes()

    def fail(source: Path, destination: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("jabs.io.labels.codec.replace_file", fail)
    with pytest.raises(OSError, match="disk full"):
        write_labels(path, _random_document(4))

    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["v.jsonl"]


def test_read_labels_reads_a_v1_file_by_content(tmp_path: Path) -> None:
    """A v1 file is read through from_v1, told apart by content and not by name."""
    path = tmp_path / "v.jsonl"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "file": "v.mp4",
                "num_frames": 50,
                "labeler": "gbeane",
                "unfragmented_labels": {"0": {"g": [{"start": 1, "end": 3, "present": True}]}},
            }
        )
    )

    document = read_labels(path)

    runs = [(r.start, r.end, r.editor) for r in document.runs()]
    assert runs == [(1, 3, Editor("gbeane", legacy=True))]


def test_read_labels_errors(tmp_path: Path) -> None:
    """A missing file raises FileNotFoundError; anything else unreadable, LabelFormatError."""
    with pytest.raises(FileNotFoundError):
        read_labels(tmp_path / "missing.jsonl")
    garbage = tmp_path / "garbage.jsonl"
    garbage.write_text("not labels at all")
    with pytest.raises(LabelFormatError):
        read_labels(garbage)
    other_json = tmp_path / "other.json"
    other_json.write_text('{"hello": "world"}')
    with pytest.raises(LabelFormatError):
        read_labels(other_json)
    bad_v2 = tmp_path / "bad.jsonl"
    bad_v2.write_text(HEADER + "\n" + _run(end=500) + "\n")
    with pytest.raises(LabelFormatError) as excinfo:
        read_labels(bad_v2)
    assert excinfo.value.line == 2
    assert str(bad_v2) in str(excinfo.value)


# ---- the header's editors map ---------------------------------------------------------

ALICE_ID = "0b6c2f9e-5f0e-4a7c-9a39-2f1b4c8f2d11"
BOB_ID = "a1b2c3d4-e5f6-4789-abcd-ef0123456789"


def test_editors_map_is_written_last_in_the_header() -> None:
    """The map follows migrated_from, sorted by name, and reads back the same."""
    document, _ = from_v1(
        {"file": "v.mp4", "num_frames": 100, "labeler": "gbeane", "unfragmented_labels": {}}
    )
    document.set_editor_id("bob", BOB_ID)
    document.set_editor_id("alice", ALICE_ID)
    document.set_label("g", 0, 0, 5, B, Editor("bob"))
    document.set_label("g", 0, 6, 9, B, Editor("alice"))

    text = encode_jsonl(document)

    assert text.splitlines()[0] == (
        '{"jabs_labels":2,"video":"v.mp4","num_frames":100,'
        '"migrated_from":{"version":1,"labeler":"gbeane"},'
        f'"editors":{{"alice":"{ALICE_ID}","bob":"{BOB_ID}"}}}}'
    )
    assert decode_jsonl(text).editor_ids == {"alice": ALICE_ID, "bob": BOB_ID}


def test_a_document_without_user_ids_has_no_editors_key() -> None:
    """Local projects never add entries, so their headers do not change."""
    document = LabelDocument.new("v.mp4", 100)
    document.set_label("g", 0, 0, 5, B, Editor("alice"))

    assert encode_jsonl(document).splitlines()[0] == HEADER


@pytest.mark.parametrize(
    "editors",
    ["{}", f'{{"nobody":"{ALICE_ID}"}}'],
    ids=["empty", "unused-name"],
)
def test_editors_map_entries_no_line_uses_are_dropped_on_write(editors: str) -> None:
    """A map with nothing a line uses is valid input, and is not written back."""
    text = HEADER[:-1] + f',"editors":{editors}}}\n' + _run() + "\n"

    document = decode_jsonl(text)

    assert encode_jsonl(document).splitlines()[0] == HEADER


def test_editors_map_survives_the_hub_form() -> None:
    """The map is a top-level key of the Hub document form."""
    document = LabelDocument.new("v.mp4", 100)
    document.set_editor_id("alice", ALICE_ID)
    document.set_label("g", 0, 0, 5, B, Editor("alice"))

    data = json.loads(json.dumps(document.to_dict()))

    assert data["editors"] == {"alice": ALICE_ID}
    assert LabelDocument.from_dict(data).editor_ids == {"alice": ALICE_ID}
    with pytest.raises(LabelFormatError, match="editors"):
        LabelDocument.from_dict({**data, "editors": {"alice": "nobody"}})


def test_editors_map_with_an_agent_run_names_the_person() -> None:
    """An agent's run names its person as editor, and the map is keyed by that name."""
    document = LabelDocument.new("v.mp4", 100)
    document.set_editor_id("alice", ALICE_ID)
    document.set_label("g", 0, 0, 5, B, Editor.agent_for(agent=AGENTS[0], user="alice"))

    header = json.loads(encode_jsonl(document).splitlines()[0])

    assert header["editors"] == {"alice": ALICE_ID}


def test_an_escaped_surrogate_pair_is_one_character() -> None:
    """Only a lone surrogate is refused: an escaped pair is a character UTF-8 can store."""
    text = HEADER + "\n" + _annotation_line(description="smile \U0001f600") + "\n"

    document = decode_jsonl(text)

    assert document.annotations()[0].description == "smile \U0001f600"
    assert encode_jsonl(document).encode("utf-8")


def test_an_escaped_backslash_before_u_is_not_a_surrogate() -> None:
    """Text that only looks like an escape is plain text."""
    text = HEADER + "\n" + _annotation_line(description="C:\\ud800") + "\n"

    assert decode_jsonl(text).annotations()[0].description == "C:\\ud800"


def test_hub_form_refuses_a_lone_surrogate() -> None:
    """A Hub document holds Python strings, which can hold a lone surrogate directly."""
    document = LabelDocument.new("v.mp4", 100)
    document.set_label("g", 0, 0, 5, B, Editor("alice"))
    data = document.to_dict()
    data["runs"][0]["behavior"] = "g\ud800"

    with pytest.raises(LabelFormatError, match="surrogate"):
        LabelDocument.from_dict(data)


def test_read_labels_accepts_nan_in_a_format_1_file(tmp_path: Path) -> None:
    """Python's json writes it, and earlier versions of JABS trained on such files."""
    block = {"start": 1, "end": 4, "present": True}
    annotation = {"start": 1, "end": 2, "tag": "t", "color": "#FF0000", "score": float("nan")}
    path = tmp_path / "a.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "file": "a.avi",
                "num_frames": 10,
                "unfragmented_labels": {"0": {"groom": [block]}},
                "annotations": [annotation],
            }
        )
    )

    document = read_labels(path)

    assert [(run.start, run.end) for run in document.runs()] == [(1, 4)]
    assert document.annotations()[0].extras is None


# ---- attribution, and the edges of the format --------------------------------------------------


def test_every_kind_of_editor_is_saved_and_read_back() -> None:
    """A legacy label that lost its mark would pass for one a person is known to have set."""
    blocks = [{"start": 0, "end": 9, "present": True}]
    entry = {"start": 1, "end": 2, "tag": "note", "color": "#fff"}
    v1 = {"file": "v.mp4", "num_frames": 100, "labeler": "ann", "annotations": [entry]}
    document, _report = from_v1({**v1, "labels": {"0": {"g": blocks}}})
    agent = Editor("bob", agent="bot/1")
    document.set_label("g", 0, 20, 29, B, agent)
    document.set_label("g", 0, 25, 29, B, Editor("bob"))
    document.clear("g", 0, 28, 29, agent, overwrite_human=True)

    read = decode_jsonl(encode_jsonl(document))

    editors = [run.editor for run in read.runs(include_cleared=True)]
    assert editors == [
        Editor("ann", legacy=True),
        agent,
        Editor("bob", proposed_by="bot/1"),
        agent,
    ]
    assert [a.editor for a in read.annotations()] == [Editor("ann", legacy=True)]
    assert encode_jsonl(document).count('"legacy":true') == 2


@pytest.mark.parametrize("number", ["1e999", "-1e999", "NaN", "Infinity"])
def test_numbers_json_does_not_have_are_refused(number: str) -> None:
    """They could be read, but the next save would fail."""
    line = (
        '{"annotation":"a","start":0,"end":1,"tag":"t","color":"c","extras":{"x":%s},"editor":"a"}'
    )
    with pytest.raises(LabelFormatError, match="line 2"):
        decode_jsonl(f"{HEADER}\n{line % number}\n")


@pytest.mark.parametrize("video", ['""', "5", "null"])
def test_the_header_needs_a_video(video: str) -> None:
    """The error names the line, as for every other problem with the file."""
    with pytest.raises(LabelFormatError, match="line 1.*video"):
        decode_jsonl(HEADER.replace('"v.mp4"', video))


def test_an_error_names_the_line_it_clashes_with() -> None:
    """A person has to find both after a git merge. The Hub's form has no lines."""
    run = '{"behavior":"g","identity":0,"start":%d,"end":%d,"present":true,"editor":"a"}'
    lines = [HEADER, run % (0, 4), run % (5, 9), run % (9, 12)]
    with pytest.raises(LabelFormatError, match=r"line 4.*9-12 overlaps.*\(line 3\)"):
        decode_jsonl("\n".join(lines))
    records = [json.loads(line) for line in lines]
    with pytest.raises(LabelFormatError, match="another run of the same track$"):
        LabelDocument.from_dict({**records[0], "runs": records[1:]})

    note = {"annotation": "a", "start": 0, "end": 1, "tag": "t", "color": "c", "editor": "a"}
    with pytest.raises(LabelFormatError, match=r"duplicate annotation id 'a' \(also line 2\)"):
        decode_jsonl("\n".join([HEADER, json.dumps(note), json.dumps(note)]))
    with pytest.raises(LabelFormatError, match="duplicate annotation id 'a'$"):
        LabelDocument.from_dict({**records[0], "annotations": [note, note]})


def test_a_file_saved_with_a_byte_order_mark_is_read(tmp_path: Path) -> None:
    """Some Windows editors add one."""
    path = tmp_path / "v.jsonl"
    path.write_text(f"\ufeff{HEADER}\n", encoding="utf-8")
    assert read_labels(path).num_frames == 100


@pytest.mark.parametrize(
    "content",
    [
        {"version": 3, "file": "v.mp4", "num_frames": 5},
        {"version": 1, "file": "v.mp4"},
        {"version": 1, "num_frames": 5},
        [1],
    ],
)
def test_other_json_files_are_not_label_files(tmp_path: Path, content: object) -> None:
    """A project.json read by mistake must not look like a video without labels."""
    path = tmp_path / "v.json"
    path.write_text(json.dumps(content))
    with pytest.raises(LabelFormatError, match="not a JABS label file"):
        read_labels(path)


def test_a_format_1_file_without_a_version_is_read(tmp_path: Path) -> None:
    """The oldest ones have none."""
    path = tmp_path / "v.json"
    path.write_text(json.dumps({"file": "v.mp4", "num_frames": 5, "labels": {}}))
    assert read_labels(path).num_frames == 5


def test_content_hash_is_the_sha_256_of_the_file() -> None:
    """Other programs can compute it too, and compare."""
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert content_hash("abc") == content_hash(b"abc") == expected


def test_write_labels_makes_the_folders_it_needs(tmp_path: Path) -> None:
    """And writes into one that is there."""
    path = tmp_path / "jabs" / "labels" / "v.jsonl"
    document = decode_jsonl(HEADER)
    for _ in range(2):
        assert write_labels(path, document) == content_hash(path.read_bytes())
    assert [p.name for p in path.parent.iterdir()] == ["v.jsonl"]


def test_files_are_read_as_binary_projects_unless_told(tmp_path: Path) -> None:
    """The file does not say, so the caller has to."""
    path = tmp_path / "v.jsonl"
    path.write_text(HEADER)
    assert decode_jsonl(HEADER).exclusive is False
    assert read_labels(path).exclusive is False
    assert read_labels(path, exclusive=True).exclusive is True
    assert LabelDocument.from_dict(json.loads(HEADER)).exclusive is False
