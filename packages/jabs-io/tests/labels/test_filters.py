"""Tests for selecting labels by provenance."""

from __future__ import annotations

import json
from typing import Any

import pytest

from jabs.io.labels import TRAINING_FILTER, AgentPolicy, Editor, LabelFilter

CLAUDE = "claude-code/claude-opus-5-5"
MCP = "jabs-mcp/claude-opus-5-5"

ALICE = Editor("alice")
BOB = Editor("bob")
ALICE_VIA_CLAUDE = Editor("alice", agent=CLAUDE)
BOB_VIA_CLAUDE = Editor("bob", agent=CLAUDE)
BOB_VIA_MCP = Editor("bob", agent=MCP)
ALICE_CONFIRMED = Editor("alice", proposed_by=CLAUDE)
LEGACY = Editor("carol", legacy=True)

EVERYONE = [ALICE, BOB, ALICE_VIA_CLAUDE, BOB_VIA_CLAUDE, BOB_VIA_MCP, ALICE_CONFIRMED, LEGACY]


def _accepted(label_filter: LabelFilter) -> set[Editor]:
    """Return which of the sample editors a filter accepts."""
    return {editor for editor in EVERYONE if label_filter.accepts(editor)}


def test_default_filter_accepts_everything() -> None:
    """LabelFilter() accepts every label, which suits reading and summaries."""
    assert _accepted(LabelFilter()) == set(EVERYONE)
    assert LabelFilter().accepts_everything


def test_users() -> None:
    """users keeps only those people's labels, including agents' labels made for them."""
    assert _accepted(LabelFilter(users=frozenset({"alice"}))) == {
        ALICE,
        ALICE_VIA_CLAUDE,
        ALICE_CONFIRMED,
    }


def test_empty_users_accepts_nothing() -> None:
    """An empty users set is not the same as None: it selects no one."""
    assert _accepted(LabelFilter(users=frozenset())) == set()


def test_exclude_users_also_excludes_their_agents() -> None:
    """Bob is accountable for agent proposals made on his behalf."""
    assert _accepted(LabelFilter(exclude_users=frozenset({"bob"}))) == {
        ALICE,
        ALICE_VIA_CLAUDE,
        ALICE_CONFIRMED,
        LEGACY,
    }


def test_agents_exclude_keeps_confirmed_proposals() -> None:
    """EXCLUDE drops unconfirmed AI labels; confirmed ones are a person's."""
    assert _accepted(LabelFilter(agents=AgentPolicy.EXCLUDE)) == {
        ALICE,
        BOB,
        ALICE_CONFIRMED,
        LEGACY,
    }


def test_agents_only() -> None:
    """ONLY isolates agents' proposals."""
    assert _accepted(LabelFilter(agents=AgentPolicy.ONLY)) == {
        ALICE_VIA_CLAUDE,
        BOB_VIA_CLAUDE,
        BOB_VIA_MCP,
    }


def test_only_agents_rejects_people_whatever_agents_says() -> None:
    """only_agents selects runs made by those agents, never people's labels."""
    label_filter = LabelFilter(only_agents=frozenset({CLAUDE}), agents=AgentPolicy.INCLUDE)

    assert _accepted(label_filter) == {ALICE_VIA_CLAUDE, BOB_VIA_CLAUDE}


def test_only_agents_with_exclude_policy_raises() -> None:
    """Selecting agents' runs while rejecting agents' runs is a contradiction."""
    with pytest.raises(ValueError, match="only_agents"):
        LabelFilter(only_agents=frozenset({CLAUDE}), agents=AgentPolicy.EXCLUDE)


def test_exclude_agents_for_every_person() -> None:
    """exclude_agents drops an agent's runs whoever it acted for, but not its confirmed ones."""
    assert _accepted(LabelFilter(exclude_agents=frozenset({CLAUDE}))) == {
        ALICE,
        BOB,
        BOB_VIA_MCP,
        ALICE_CONFIRMED,
        LEGACY,
    }


def test_legacy_false_drops_legacy_runs() -> None:
    """legacy=False drops labels converted from v1 whose author is unknown."""
    assert _accepted(LabelFilter(legacy=False)) == set(EVERYONE) - {LEGACY}


def test_nested_exclude_drops_only_agent_runs_for_bob() -> None:
    """The ADR's example: exclude only the agent runs made for Bob, not Bob's own."""
    label_filter = LabelFilter(
        exclude=LabelFilter(users=frozenset({"bob"}), agents=AgentPolicy.ONLY)
    )

    assert _accepted(label_filter) == set(EVERYONE) - {BOB_VIA_CLAUDE, BOB_VIA_MCP}


def test_selection_for_remove_where() -> None:
    """users plus ONLY selects exactly the agent runs made for one person."""
    label_filter = LabelFilter(users=frozenset({"bob"}), agents=AgentPolicy.ONLY)

    assert _accepted(label_filter) == {BOB_VIA_CLAUDE, BOB_VIA_MCP}


def test_doubly_nested_exclude() -> None:
    """An exclude inside an exclude puts back what the inner filter selects."""
    inner = LabelFilter(users=frozenset({"bob"}), exclude=LabelFilter(agents=AgentPolicy.ONLY))
    label_filter = LabelFilter(exclude=inner)

    # inner selects Bob's own labels only, so everything else is accepted
    assert _accepted(label_filter) == set(EVERYONE) - {BOB}


def test_every_field_must_pass() -> None:
    """A label is accepted only if it passes every field."""
    label_filter = LabelFilter(
        users=frozenset({"alice", "bob"}),
        exclude_users=frozenset({"alice"}),
        agents=AgentPolicy.ONLY,
        exclude_agents=frozenset({MCP}),
    )

    assert _accepted(label_filter) == {BOB_VIA_CLAUDE}


def test_training_filter_excludes_unconfirmed_ai_labels() -> None:
    """The default for anything that fits a model leaves out unconfirmed AI labels."""
    assert LabelFilter(agents=AgentPolicy.EXCLUDE) == TRAINING_FILTER
    assert not TRAINING_FILTER.accepts(ALICE_VIA_CLAUDE)
    assert TRAINING_FILTER.accepts(ALICE_CONFIRMED)
    assert TRAINING_FILTER.accepts(LEGACY)


def test_collections_are_normalized_to_frozensets() -> None:
    """Lists and sets are accepted and stored as frozensets, so filters compare and hash."""
    label_filter = LabelFilter(users=["a", "b"], exclude_agents={CLAUDE})  # type: ignore[arg-type]

    assert label_filter.users == frozenset({"a", "b"})
    assert label_filter.exclude_agents == frozenset({CLAUDE})
    assert label_filter == LabelFilter(
        users=frozenset({"b", "a"}), exclude_agents=frozenset({CLAUDE})
    )
    hash(label_filter)


def test_agent_policy_from_string() -> None:
    """agents may be given as the policy's string value."""
    assert LabelFilter(agents="exclude").agents is AgentPolicy.EXCLUDE  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [{"users": "alice"}, {"exclude_users": "bob"}, {"users": [1]}, {"agents": "sometimes"}],
    ids=["bare-string-users", "bare-string-exclude-users", "non-string-name", "unknown-policy"],
)
def test_invalid_fields_raise(kwargs: dict[str, Any]) -> None:
    """A bare string is not a collection of names, and the policy must be known."""
    with pytest.raises(ValueError):
        LabelFilter(**kwargs)


_ROUND_TRIP_FILTERS = [
    LabelFilter(),
    LabelFilter(users=frozenset({"b", "a"})),
    LabelFilter(users=frozenset()),
    LabelFilter(exclude_users=frozenset({"bob"})),
    LabelFilter(agents=AgentPolicy.EXCLUDE),
    LabelFilter(agents=AgentPolicy.ONLY),
    LabelFilter(only_agents=frozenset({CLAUDE, MCP})),
    LabelFilter(exclude_agents=frozenset({MCP})),
    LabelFilter(legacy=False),
    LabelFilter(exclude=LabelFilter(users=frozenset({"bob"}), agents=AgentPolicy.ONLY)),
    LabelFilter(
        users=frozenset({"alice", "bob"}),
        exclude_users=frozenset({"carol"}),
        agents=AgentPolicy.ONLY,
        only_agents=frozenset({CLAUDE}),
        exclude_agents=frozenset({MCP}),
        legacy=False,
        exclude=LabelFilter(exclude=LabelFilter(legacy=False)),
    ),
]


@pytest.mark.parametrize("label_filter", _ROUND_TRIP_FILTERS, ids=lambda f: f.describe())
def test_to_dict_from_dict_round_trip(label_filter: LabelFilter) -> None:
    """A filter survives JSON, as classifiers and training exports record it."""
    data = json.loads(json.dumps(label_filter.to_dict()))

    assert LabelFilter.from_dict(data) == label_filter


def test_to_dict_writes_only_non_default_fields_sorted() -> None:
    """The recorded form is minimal and deterministic."""
    assert LabelFilter().to_dict() == {}
    assert LabelFilter(users=frozenset({"b", "a"}), legacy=False).to_dict() == {
        "users": ["a", "b"],
        "legacy": False,
    }
    assert LabelFilter(users=frozenset()).to_dict() == {"users": []}


def test_to_dict_nests_exclude() -> None:
    """A nested exclude is written as a nested object."""
    label_filter = LabelFilter(exclude=LabelFilter(agents=AgentPolicy.ONLY))

    assert label_filter.to_dict() == {"exclude": {"agents": "only"}}


@pytest.mark.parametrize(
    "data",
    [
        {"user": ["alice"]},
        {"legacy": "no"},
        {"exclude": ["bob"]},
        {"users": "alice"},
        {"agents": "never"},
        {"exclude": {"bogus": 1}},
    ],
    ids=[
        "unknown-key",
        "non-bool-legacy",
        "non-object-exclude",
        "bare-string",
        "unknown-policy",
        "bad-nested",
    ],
)
def test_from_dict_rejects_bad_input(data: dict[str, Any]) -> None:
    """Unknown keys and wrong types are refused rather than ignored."""
    with pytest.raises(ValueError):
        LabelFilter.from_dict(data)


def test_describe() -> None:
    """describe() summarizes a filter for reports."""
    assert LabelFilter().describe() == "all labels"
    text = LabelFilter(exclude_users=frozenset({"bob"}), agents=AgentPolicy.EXCLUDE).describe()
    assert "bob" in text
    assert "AI" in text


def test_from_dict_refuses_an_exclude_that_is_not_a_filter() -> None:
    """The error is one that callers report, not a crash."""
    with pytest.raises(ValueError, match="exclude must be an object"):
        LabelFilter.from_dict({"exclude": ["bob"]})
