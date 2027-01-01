"""Tests for counting where labels came from: people, confirmed proposals, AI and legacy."""

from __future__ import annotations

import json

import pytest

from jabs.io.labels import (
    TRAINING_FILTER,
    AgentPolicy,
    Editor,
    LabelDocument,
    LabelFilter,
    LabelProvenance,
    LabelSource,
    LabelValue,
    decode_jsonl,
    label_source,
)

CLAUDE = "claude-code/claude-opus-5-5"

# One video, every kind of label:
# grooming identity 0: alice 0-9 and her agent 10-14, one bout of two sources;
# grooming identity 1: a proposal alice confirmed 20-24, her agent's unconfirmed 25-29 (one
# bout), and not-behavior by bob 30-34; rearing identity 0: legacy 40-49 by carol, and a
# marker 50-59 where bob cleared a label, which is not a label.
DOCUMENT = "\n".join(
    [
        '{"jabs_labels":2,"video":"v.mp4","num_frames":100}',
        '{"behavior":"grooming","identity":0,"start":0,"end":9,"present":true,"editor":"alice"}',
        '{"behavior":"grooming","identity":0,"start":10,"end":14,"present":true,'
        f'"editor":"alice","agent":"{CLAUDE}"}}',
        '{"behavior":"grooming","identity":1,"start":20,"end":24,"present":true,'
        f'"editor":"alice","proposed_by":"{CLAUDE}"}}',
        '{"behavior":"grooming","identity":1,"start":25,"end":29,"present":true,'
        f'"editor":"alice","agent":"{CLAUDE}"}}',
        '{"behavior":"grooming","identity":1,"start":30,"end":34,"present":false,"editor":"bob"}',
        '{"behavior":"rearing","identity":0,"start":40,"end":49,"present":true,'
        '"editor":"carol","legacy":true}',
        '{"behavior":"rearing","identity":0,"start":50,"end":59,"cleared":true,"editor":"bob"}',
        "",
    ]
)

PERSON = LabelSource.PERSON
CONFIRMED = LabelSource.CONFIRMED
AI = LabelSource.AI
LEGACY = LabelSource.LEGACY


@pytest.fixture
def document() -> LabelDocument:
    """The document described by DOCUMENT."""
    return decode_jsonl(DOCUMENT)


@pytest.mark.parametrize(
    ("editor", "expected"),
    [
        (Editor("alice"), PERSON),
        (Editor("alice", proposed_by=CLAUDE), CONFIRMED),
        (Editor("alice", agent=CLAUDE), AI),
        (Editor("alice", legacy=True), LEGACY),
        (Editor("alice", proposed_by=CLAUDE, legacy=True), LEGACY),
    ],
    ids=["person", "confirmed", "ai", "legacy", "legacy-wins"],
)
def test_label_source(editor: Editor, expected: LabelSource) -> None:
    """Each editor maps to one source; legacy wins, since the author is unknown."""
    assert label_source(editor) is expected


def test_label_source_values() -> None:
    """The sources are recorded by these names in classifiers and training exports."""
    assert [s.value for s in LabelSource] == ["person", "confirmed", "ai", "legacy"]


def test_default_provenance_counts_every_label(document: LabelDocument) -> None:
    """With the default filter, every label counts and every label is used."""
    record = LabelProvenance()
    record.add(document)

    assert record.label_filter == LabelFilter()
    assert record.frames == {PERSON: 15, CONFIRMED: 5, AI: 10, LEGACY: 10}
    assert record.bouts == {PERSON: 2, CONFIRMED: 1, AI: 2, LEGACY: 1}
    assert record.used_frames == record.frames
    assert record.used_bouts == record.bouts
    assert record.left_out_frames == 0


def test_training_filter_leaves_out_unconfirmed_ai_labels(document: LabelDocument) -> None:
    """The training filter uses people's, confirmed and legacy labels, and not the AI's."""
    record = LabelProvenance(TRAINING_FILTER)
    record.add(document)

    assert record.frames == {PERSON: 15, CONFIRMED: 5, AI: 10, LEGACY: 10}
    assert record.used_frames == {PERSON: 15, CONFIRMED: 5, AI: 0, LEGACY: 10}
    # a bout counts toward every source in it, after the filter splits it
    assert record.bouts == {PERSON: 2, CONFIRMED: 1, AI: 2, LEGACY: 1}
    assert record.used_bouts == {PERSON: 2, CONFIRMED: 1, AI: 0, LEGACY: 1}
    assert record.left_out_frames == 10


def test_filter_leaving_out_legacy_labels(document: LabelDocument) -> None:
    """legacy=False leaves out labels converted from format 1."""
    record = LabelProvenance(LabelFilter(legacy=False))
    record.add(document)

    assert record.used_frames == {PERSON: 15, CONFIRMED: 5, AI: 10, LEGACY: 0}
    assert record.used_bouts[LEGACY] == 0
    assert record.left_out_frames == 10


def test_provenance_of_some_behaviors(document: LabelDocument) -> None:
    """Only the behaviors trained are counted."""
    record = LabelProvenance()
    record.add(document, behaviors=["rearing"])

    assert record.frames == {PERSON: 0, CONFIRMED: 0, AI: 0, LEGACY: 10}
    assert record.bouts == {PERSON: 0, CONFIRMED: 0, AI: 0, LEGACY: 1}


def test_provenance_of_no_behaviors(document: LabelDocument) -> None:
    """An empty list of behaviors counts nothing, unlike None."""
    record = LabelProvenance()
    record.add(document, behaviors=[])

    assert sum(record.frames.values()) == 0
    assert sum(record.bouts.values()) == 0


def test_provenance_adds_up_over_documents(document: LabelDocument) -> None:
    """Counting two documents adds their counts."""
    record = LabelProvenance(TRAINING_FILTER)
    record.add(document)
    record.add(document)

    assert record.frames == {PERSON: 30, CONFIRMED: 10, AI: 20, LEGACY: 20}
    assert record.used_frames[AI] == 0
    assert record.left_out_frames == 20


def test_provenance_of_an_empty_document() -> None:
    """A document without labels counts nothing."""
    record = LabelProvenance()
    record.add(LabelDocument.new("v.mp4", 10))

    assert sum(record.frames.values()) == 0
    assert record.describe() == ["Labels used: all labels"]


def test_provenance_dict_round_trip(document: LabelDocument) -> None:
    """to_dict and from_dict keep the filter and every count."""
    label_filter = LabelFilter(agents=AgentPolicy.EXCLUDE, exclude_users={"bob"})
    record = LabelProvenance(label_filter)
    record.add(document)

    data = record.to_dict()
    restored = LabelProvenance.from_dict(data)

    assert data["label_filter"] == {"exclude_users": ["bob"], "agents": "exclude"}
    assert data["frames"] == {"person": 15, "confirmed": 5, "ai": 10, "legacy": 10}
    assert restored == record


def test_provenance_from_dict_fills_in_missing_counts() -> None:
    """A record missing some counts reads them as zero, with the default filter."""
    restored = LabelProvenance.from_dict({"frames": {"person": 3}})

    assert restored.label_filter == LabelFilter()
    assert restored.frames == {PERSON: 3, CONFIRMED: 0, AI: 0, LEGACY: 0}
    assert restored.used_bouts == {PERSON: 0, CONFIRMED: 0, AI: 0, LEGACY: 0}


def test_provenance_to_json_is_compact_and_sorted(document: LabelDocument) -> None:
    """to_json is compact, sorted JSON of to_dict, for a file attribute."""
    record = LabelProvenance(TRAINING_FILTER)
    record.add(document)

    text = record.to_json()

    assert json.loads(text) == record.to_dict()
    assert text == json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":"))
    assert " " not in text


def test_describe_says_which_labels_were_used(document: LabelDocument) -> None:
    """describe names the filter and, per source with labels, the frames, bouts and use."""
    record = LabelProvenance(TRAINING_FILTER)
    record.add(document)

    assert record.describe() == [
        "Labels used: no unconfirmed AI labels",
        "  labeled by people: 15 frames in 2 bouts (used)",
        "  confirmed by people from AI proposals: 5 frames in 1 bouts (used)",
        "  unconfirmed AI labels: 10 frames in 2 bouts (left out)",
        "  legacy (format 1, author unknown): 10 frames in 1 bouts (used)",
    ]


def test_describe_a_source_partly_used(document: LabelDocument) -> None:
    """A source the filter lets through in part says how many frames were used."""
    record = LabelProvenance(LabelFilter(exclude_users={"bob"}))
    record.add(document)

    assert "  labeled by people: 15 frames in 2 bouts (10 used)" in record.describe()


def test_describe_leaves_out_sources_without_labels() -> None:
    """A source with no labels is not listed."""
    document = LabelDocument.new("v.mp4", 10)
    document.set_label("grooming", 0, 0, 4, LabelValue.BEHAVIOR, Editor("alice"))
    record = LabelProvenance()
    record.add(document)

    assert record.describe() == [
        "Labels used: all labels",
        "  labeled by people: 5 frames in 1 bouts (used)",
    ]
