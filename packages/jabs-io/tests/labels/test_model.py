"""Tests for the label API's value types: editors, edits, runs, bouts and annotations."""

from __future__ import annotations

import json
import uuid

import numpy as np
import pytest

from jabs.io.labels import (
    AGENT_ENV_VAR,
    EDITOR_ENV_VAR,
    UNKNOWN_EDITOR,
    Bout,
    EditOp,
    Editor,
    EditResult,
    LabelDocument,
    LabelEdit,
    LabelRun,
    LabelValue,
    TimelineAnnotation,
    resolve_editor_name,
    write_labeler_name,
)
from jabs.io.labels import model as model_module
from jabs.io.labels.model import same_annotation

AGENT = "claude-code/claude-opus-5-5"


# ---- LabelValue -------------------------------------------------------------------


def test_label_values_match_track_labels() -> None:
    """The values are the ones TrackLabels.Label has always used."""
    assert (LabelValue.NONE, LabelValue.NOT_BEHAVIOR, LabelValue.BEHAVIOR) == (-1, 0, 1)


# ---- Editor -----------------------------------------------------------------------


def test_human_editor() -> None:
    """A person's editor has no agent and is not an agent."""
    editor = Editor.human("gbeane")

    assert editor == Editor("gbeane")
    assert editor.agent is None
    assert not editor.is_agent


def test_agent_editor_names_the_person() -> None:
    """An agent always writes on a person's behalf."""
    editor = Editor.agent_for(agent=AGENT, user="gbeane")

    assert editor.user == "gbeane"
    assert editor.agent == AGENT
    assert editor.is_agent


def test_agent_for_requires_keywords() -> None:
    """agent_for cannot be called with the person and the agent swapped by position."""
    with pytest.raises(TypeError):
        Editor.agent_for(AGENT, "gbeane")  # type: ignore[misc]


def test_confirmed_proposal_is_not_an_agent() -> None:
    """A label a person confirmed is a person's label, which still names the proposer."""
    editor = Editor("gbeane", proposed_by=AGENT)

    assert not editor.is_agent
    assert editor.proposed_by == AGENT


@pytest.mark.parametrize(
    "kwargs",
    [
        {"user": ""},
        {"user": " gbeane"},
        {"user": "gbeane", "agent": "bad agent"},
        {"user": "gbeane", "agent": ""},
        {"user": "gbeane", "proposed_by": "bad agent"},
        {"user": "gbeane", "agent": AGENT, "proposed_by": AGENT},
        {"user": "gbeane", "legacy": 1},
    ],
    ids=[
        "empty-user",
        "padded-user",
        "invalid-agent",
        "empty-agent",
        "invalid-proposed-by",
        "proposed-by-with-agent",
        "non-bool-legacy",
    ],
)
def test_invalid_editors_raise(kwargs: dict[str, object]) -> None:
    """An editor that the file format could not hold cannot be made."""
    with pytest.raises(ValueError):
        Editor(**kwargs)  # type: ignore[arg-type]


def test_writer_drops_the_label_only_fields() -> None:
    """The writer of a confirmed or legacy label is the plain person."""
    assert Editor("a", proposed_by=AGENT).writer == Editor("a")
    assert Editor("a", legacy=True).writer == Editor("a")
    assert Editor("a", agent=AGENT).writer == Editor("a", agent=AGENT)


def test_describe() -> None:
    """describe() reads as blame prints it."""
    assert Editor("gbeane").describe() == "gbeane"
    assert Editor("gbeane", agent=AGENT).describe() == f"gbeane via {AGENT}"
    assert "proposed by" in Editor("gbeane", proposed_by=AGENT).describe()
    assert "legacy" in Editor("gbeane", legacy=True).describe()


def test_editors_are_hashable_values() -> None:
    """Equal editors hash equally, so they can key an editor table."""
    assert {Editor("a"), Editor("a"), Editor("a", agent=AGENT)} == {
        Editor("a"),
        Editor("a", agent=AGENT),
    }


def test_unknown_editor() -> None:
    """The reserved editor for unattributed labels is 'unknown'."""
    assert Editor("unknown") == UNKNOWN_EDITOR


# ---- Editor.from_environment ------------------------------------------------------


@pytest.fixture
def os_user(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Control what getpass.getuser() returns; set element 0 to a name or an exception."""
    holder: list[object] = ["os-user"]

    def fake_getuser() -> str:
        value = holder[0]
        if isinstance(value, BaseException):
            raise value
        return value  # type: ignore[return-value]

    monkeypatch.setattr(model_module.getpass, "getuser", fake_getuser)
    return holder


def test_explicit_user_wins(monkeypatch: pytest.MonkeyPatch, os_user: list[object]) -> None:
    """An explicit editor beats every configured one."""
    monkeypatch.setenv(EDITOR_ENV_VAR, "env-user")
    write_labeler_name("pref-user")

    assert Editor.from_environment(user="explicit", store_user="store-user").user == "explicit"


def test_jabs_editor_beats_store_preference_and_os(
    monkeypatch: pytest.MonkeyPatch, os_user: list[object]
) -> None:
    """JABS_EDITOR comes second."""
    monkeypatch.setenv(EDITOR_ENV_VAR, "env-user")
    write_labeler_name("pref-user")

    assert Editor.from_environment(store_user="store-user").user == "env-user"


def test_store_user_beats_preference_and_os(os_user: list[object]) -> None:
    """The labeler ID confirmed for an external store comes third."""
    write_labeler_name("pref-user")

    assert Editor.from_environment(store_user="store-user").user == "store-user"


def test_preference_beats_os_user(os_user: list[object]) -> None:
    """The Labeler name preference comes before the OS user name."""
    write_labeler_name("pref-user")

    assert Editor.from_environment().user == "pref-user"


def test_os_user_is_the_fallback(os_user: list[object]) -> None:
    """Without anything configured, the OS user name is used, as Project.labeler does today."""
    assert Editor.from_environment().user == "os-user"


@pytest.mark.parametrize(
    "os_value",
    [KeyError("no user"), OSError("no user"), " padded", ""],
    ids=["key-error", "os-error", "invalid-name", "empty"],
)
def test_unknown_is_the_last_resort(os_user: list[object], os_value: object) -> None:
    """If no name can be found, the reserved editor 'unknown' is used."""
    os_user[0] = os_value

    assert Editor.from_environment() == UNKNOWN_EDITOR


def test_invalid_store_user_is_skipped(os_user: list[object]) -> None:
    """A store labeler ID that is not a valid editor name falls through to the next source."""
    assert Editor.from_environment(store_user=" bad").user == "os-user"


def test_invalid_explicit_user_raises() -> None:
    """An explicit editor that is not a valid name is an error, not a fallback."""
    with pytest.raises(ValueError):
        Editor.from_environment(user=" bad")


def test_invalid_jabs_editor_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A JABS_EDITOR that is not a valid name is an error, not a fallback."""
    monkeypatch.setenv(EDITOR_ENV_VAR, "bad\nname")

    with pytest.raises(ValueError, match=EDITOR_ENV_VAR):
        Editor.from_environment()


def test_empty_jabs_editor_is_ignored(
    monkeypatch: pytest.MonkeyPatch, os_user: list[object]
) -> None:
    """An empty JABS_EDITOR counts as unset."""
    monkeypatch.setenv(EDITOR_ENV_VAR, "")

    assert Editor.from_environment().user == "os-user"


def test_agent_from_jabs_agent(monkeypatch: pytest.MonkeyPatch, os_user: list[object]) -> None:
    """JABS_AGENT names the agent when none is given."""
    monkeypatch.setenv(AGENT_ENV_VAR, AGENT)

    editor = Editor.from_environment(user="gbeane")

    assert editor == Editor("gbeane", agent=AGENT)


def test_explicit_agent_beats_jabs_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit agent wins over JABS_AGENT."""
    monkeypatch.setenv(AGENT_ENV_VAR, "other/agent")

    assert Editor.from_environment(user="gbeane", agent=AGENT).agent == AGENT


def test_no_agent_by_default(os_user: list[object]) -> None:
    """Without JABS_AGENT or an explicit agent, the editor is a person."""
    assert not Editor.from_environment(user="gbeane").is_agent


def test_invalid_jabs_agent_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """An invalid agent name is refused, never silently dropped."""
    monkeypatch.setenv(AGENT_ENV_VAR, "not an agent")

    with pytest.raises(ValueError):
        Editor.from_environment(user="gbeane")


def test_resolve_editor_name_matches_from_environment(os_user: list[object]) -> None:
    """resolve_editor_name is the person half of from_environment."""
    write_labeler_name("pref-user")

    assert resolve_editor_name() == Editor.from_environment().user == "pref-user"


# ---- LabelRun and Bout ------------------------------------------------------------


def test_label_run_properties() -> None:
    """A run's length is inclusive, and a NONE run is a cleared run."""
    run = LabelRun("g", 0, 10, 19, LabelValue.BEHAVIOR, Editor("a"))
    cleared = LabelRun("g", 0, 10, 19, LabelValue.NONE, Editor("a"))

    assert run.length == 10
    assert not run.cleared
    assert cleared.cleared


@pytest.mark.parametrize(
    ("editors", "mixed"),
    [
        ({Editor("a")}, False),
        ({Editor("a"), Editor("a", proposed_by=AGENT)}, False),
        ({Editor("a"), Editor("a", legacy=True)}, False),
        ({Editor("a"), Editor("b")}, True),
        ({Editor("a"), Editor("a", agent=AGENT)}, True),
    ],
    ids=["one-person", "confirmed-proposal", "legacy-same-person", "two-people", "person-agent"],
)
def test_bout_mixed(editors: set[Editor], mixed: bool) -> None:
    """A bout is mixed if more than one person or agent set it; a confirmation is not mixing."""
    bout = Bout("g", 0, 0, 9, LabelValue.BEHAVIOR, frozenset(editors))

    assert bout.mixed is mixed
    assert bout.length == 10


# ---- LabelEdit and EditResult ------------------------------------------------------


def test_label_edit_round_trips_through_dict() -> None:
    """An edit survives to_dict and from_dict."""
    edit = LabelEdit(EditOp.SET, "grooming", 1, 10, 20, LabelValue.NOT_BEHAVIOR)

    assert edit.to_dict() == {
        "op": "set",
        "behavior": "grooming",
        "identity": 1,
        "start": 10,
        "end": 20,
        "value": "not-behavior",
    }
    assert LabelEdit.from_dict(edit.to_dict()) == edit


def test_label_edit_without_value_omits_it() -> None:
    """A clear or confirm has no value key."""
    edit = LabelEdit(EditOp.CLEAR, "grooming", 0, 1, 2)

    assert "value" not in edit.to_dict()
    assert LabelEdit.from_dict(edit.to_dict()) == edit


@pytest.mark.parametrize(
    ("raw", "value"),
    [
        ("behavior", LabelValue.BEHAVIOR),
        ("not-behavior", LabelValue.NOT_BEHAVIOR),
        ("NOT_BEHAVIOR", LabelValue.NOT_BEHAVIOR),
        (1, LabelValue.BEHAVIOR),
        (0, LabelValue.NOT_BEHAVIOR),
    ],
    ids=["name", "dashed", "upper-underscore", "one", "zero"],
)
def test_label_edit_reads_values_by_name_or_number(raw: object, value: LabelValue) -> None:
    """A value may be given by name or by number."""
    data = {"op": "set", "behavior": "g", "identity": 0, "start": 0, "end": 1, "value": raw}

    assert LabelEdit.from_dict(data).value is value


def test_label_edit_ignores_extra_keys() -> None:
    """Keys such as video, which apply sends with each edit, are ignored."""
    data = {"op": "clear", "behavior": "g", "identity": 0, "start": 0, "end": 1, "video": "v.mp4"}

    assert LabelEdit.from_dict(data) == LabelEdit(EditOp.CLEAR, "g", 0, 0, 1)


@pytest.mark.parametrize(
    "data",
    [
        {"behavior": "g", "identity": 0, "start": 0, "end": 1},
        {"op": "paint", "behavior": "g", "identity": 0, "start": 0, "end": 1},
        {"op": "set", "behavior": "", "identity": 0, "start": 0, "end": 1, "value": 1},
        {"op": "set", "behavior": "g", "identity": "0", "start": 0, "end": 1, "value": 1},
        {"op": "set", "behavior": "g", "identity": 0, "start": 0.5, "end": 1, "value": 1},
        {"op": "set", "behavior": "g", "identity": 0, "start": True, "end": 1, "value": 1},
        {"op": "set", "behavior": "g", "identity": 0, "start": 0, "end": 1, "value": "maybe"},
        {"op": "set", "behavior": "g", "identity": 0, "start": 0, "end": 1, "value": 7},
    ],
    ids=[
        "no-op",
        "unknown-op",
        "empty-behavior",
        "string-identity",
        "float-start",
        "bool-start",
        "unknown-value-name",
        "unknown-value-number",
    ],
)
def test_label_edit_from_dict_rejects_bad_input(data: dict[str, object]) -> None:
    """A malformed edit is refused with ValueError."""
    with pytest.raises(ValueError):
        LabelEdit.from_dict(data)


def test_edit_results_add_up() -> None:
    """EditResults sum field by field."""
    total = EditResult(1, 2, 3) + EditResult(10, 20, 30)

    assert total == EditResult(11, 22, 33)
    assert total.to_dict() == {
        "frames_changed": 11,
        "frames_skipped": 22,
        "annotations_deleted": 33,
    }


# ---- TimelineAnnotation -----------------------------------------------------------


def test_annotation_defaults() -> None:
    """An annotation is video-wide and unattributed until a document stamps it."""
    annotation = TimelineAnnotation("id1", 0, 5, "odd", "#FF0000")

    assert annotation.identity is None
    assert annotation.description is None
    assert annotation.extras is None
    assert annotation.editor == UNKNOWN_EDITOR


@pytest.mark.parametrize(
    "kwargs",
    [
        {"id": ""},
        {"start": -1},
        {"start": 6, "end": 5},
        {"start": 1.5},
        {"identity": -1},
        {"identity": True},
        {"tag": ""},
        {"color": 5},
        {"description": 5},
    ],
    ids=[
        "empty-id",
        "negative-start",
        "reversed",
        "float-start",
        "negative-identity",
        "bool-identity",
        "empty-tag",
        "non-string-color",
        "non-string-description",
    ],
)
def test_invalid_annotations_raise(kwargs: dict[str, object]) -> None:
    """An annotation the format could not hold cannot be made."""
    fields: dict[str, object] = {"id": "id1", "start": 0, "end": 5, "tag": "odd", "color": "#F00"}
    fields.update(kwargs)

    with pytest.raises(ValueError):
        TimelineAnnotation(**fields)  # type: ignore[arg-type]


def test_same_content_ignores_the_editor() -> None:
    """Two annotations that differ only in who wrote them have the same content."""
    a = TimelineAnnotation("id1", 0, 5, "odd", "#F00", editor=Editor("a"))
    b = TimelineAnnotation("id1", 0, 5, "odd", "#F00", editor=Editor("b", agent=AGENT))
    c = TimelineAnnotation("id1", 0, 6, "odd", "#F00", editor=Editor("a"))

    assert a.same_content(b)
    assert not a.same_content(c)


# ---- what callers pass ------------------------------------------------------------------------


def test_editors_sort_by_user_and_then_agent() -> None:
    """A person comes before the agents that act for them."""
    editors = [Editor("a"), Editor("a", agent="bot/1"), Editor("a", agent="bot/2"), Editor("b")]
    mixed = [editors[i] for i in (3, 1, 0, 2)]
    assert sorted(mixed, key=Editor.sort_key) == editors


@pytest.mark.parametrize("name", ["", " x", "a\nb"])
def test_an_editor_name_given_to_a_command_is_checked(name: str) -> None:
    """The name of nobody valid would be written on every label."""
    with pytest.raises(ValueError, match="invalid editor name"):
        resolve_editor_name(user=name)


def test_an_edit_takes_plain_and_numpy_numbers() -> None:
    """Frames often come from an array; the document and JSON need plain integers."""
    edit = LabelEdit(EditOp.SET, "g", np.int64(1), np.int32(2), np.int16(3), 1)  # type: ignore[arg-type]
    assert edit.value is LabelValue.BEHAVIOR
    assert [type(n) for n in (edit.identity, edit.start, edit.end)] == [int] * 3
    assert LabelEdit.from_dict(json.loads(json.dumps(edit.to_dict()))) == edit
    with pytest.raises(ValueError):
        LabelEdit.from_dict({**edit.to_dict(), "value": True})


def test_the_same_annotation_in_two_projects() -> None:
    """The same id, or an id made for one that had none and the same frames, tag and identity."""

    def note(annotation_id: str, **fields: object) -> TimelineAnnotation:
        given = {"start": 1, "end": 2, "tag": "Note", "identity": 0, **fields}
        return TimelineAnnotation(annotation_id, color="#fff", **given)  # type: ignore[arg-type]

    made = str(uuid.uuid5(uuid.NAMESPACE_URL, "x"))
    random_id = "11111111-1111-4111-8111-111111111111"
    assert same_annotation(note("a"), note("a", start=0, tag="other")) is True
    assert same_annotation(note("a"), note(random_id)) is False
    assert same_annotation(note("a"), note(made, tag="note", description="d")) is True
    assert same_annotation(note(made), note("a")) is True
    for field in ({"start": 0}, {"end": 3}, {"tag": "other"}, {"identity": 1}):
        assert same_annotation(note(made), note("a", **field)) is False


def test_a_patch_reads_as_unlabeled_where_it_holds_nothing() -> None:
    """One entry for each frame of the span."""
    document = LabelDocument("v.mp4", 10)
    values, editors = document.capture(0, [(2, 4)]).state("g", 0)
    assert values.tolist() == [LabelValue.NONE] * 3
    assert editors == [None] * 3
