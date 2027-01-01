"""Value types of the label API: label values, editors, runs, bouts, edits and annotations.

Everything here is immutable. :class:`~jabs.io.labels.document.LabelDocument` holds the
mutable state of one video's labels and hands these values out.
"""

from __future__ import annotations

import enum
import getpass
import logging
import os
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from .names import is_storable_text, is_valid_agent_name, is_valid_editor_name
from .preferences import read_labeler_name

logger = logging.getLogger(__name__)

EDITOR_ENV_VAR: Final = "JABS_EDITOR"
"""Environment variable naming the person who is labeling."""

AGENT_ENV_VAR: Final = "JABS_AGENT"
"""Environment variable naming the agent that is labeling for a person."""

ABSENT: Final = "<absent>"
"""The version of a video that has no label document.

It differs from every version token a store gives a document: a local store's tokens are
SHA-256 hex digests, and a remote store's are its own version numbers.
"""


def _plain_int(value: Any) -> Any:
    """Return a NumPy integer as an int, and anything else as it is, for the caller to check."""
    return int(value) if isinstance(value, np.integer) else value


def json_value(value: Any, where: str) -> Any:
    """Return a copy of a value as it is after it is written to a label file and read back.

    Args:
        value: Anything made of the types JSON has. Tuples become lists.
        where: What the value is, for the error.

    Raises:
        ValueError: If a label file cannot hold it: another type, a key that is not a string,
            NaN, an infinity, or a lone surrogate.
    """
    value = _plain_int(value)
    if isinstance(value, str):
        if not is_storable_text(value):
            raise ValueError(f"{where} is not valid Unicode: {value!r}")
        return value
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError(f"{where} must not hold {value!r}")
        return float(value)
    if isinstance(value, list | tuple):
        return [json_value(item, where) for item in value]
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ValueError(f"{where} must have strings as keys: {value!r}")
        return {json_value(k, where): json_value(v, where) for k, v in value.items()}
    raise ValueError(f"{where} must not hold a {type(value).__name__}: {value!r}")


def is_migration_record(value: object) -> bool:
    """Return whether a value is a valid ``migrated_from`` header value."""
    return (
        isinstance(value, dict)
        and set(value) == {"version", "labeler"}
        and _is_int(value["version"])
        and value["version"] == 1
        and (value["labeler"] is None or isinstance(value["labeler"], str))
    )


class LabelValue(enum.IntEnum):
    """The label of one frame of one track."""

    NONE = -1
    NOT_BEHAVIOR = 0
    BEHAVIOR = 1


@dataclass(frozen=True, slots=True)
class Editor:
    """Who set a label: the accountable person, and the agent if one acted for them.

    Attributes:
        user: The person accountable for the label.
        agent: The automated agent that set it for ``user``, or None for a person's label.
        proposed_by: The agent whose proposal ``user`` confirmed. Never set with ``agent``.
        legacy: True for a label converted from label format 1 that no write has
            re-stamped since, so whether a person or an AI set it is unknown.

    Raises:
        ValueError: If a name is invalid, or ``agent`` and ``proposed_by`` are both set.
    """

    user: str
    agent: str | None = None
    proposed_by: str | None = None
    legacy: bool = False

    def __post_init__(self) -> None:
        """Check the names."""
        if not is_valid_editor_name(self.user):
            raise ValueError(f"invalid editor name: {self.user!r}")
        if self.agent is not None and not is_valid_agent_name(self.agent):
            raise ValueError(f"invalid agent name: {self.agent!r}")
        if self.proposed_by is not None:
            if not is_valid_agent_name(self.proposed_by):
                raise ValueError(f"invalid agent name in proposed_by: {self.proposed_by!r}")
            if self.agent is not None:
                raise ValueError("an agent's label cannot also name the agent that proposed it")
        if not isinstance(self.legacy, bool):
            raise ValueError(f"legacy must be a bool, not {self.legacy!r}")

    @property
    def is_agent(self) -> bool:
        """Whether an agent set the label. A confirmed proposal is a person's label."""
        return self.agent is not None

    @property
    def writer(self) -> Editor:
        """The editor as it writes: the same user and agent, without the label-only fields."""
        if self.proposed_by is None and not self.legacy:
            return self
        return Editor(self.user, self.agent)

    def sort_key(self) -> tuple[str, str, str, bool]:
        """Return a key that orders editors by user, then agent, then the label-only fields."""
        return (self.user, self.agent or "", self.proposed_by or "", self.legacy)

    def describe(self) -> str:
        """Describe the editor in a few words, as ``blame`` prints it."""
        text = self.user
        if self.agent is not None:
            text += f" via {self.agent}"
        if self.proposed_by is not None:
            text += f" (proposed by {self.proposed_by})"
        if self.legacy:
            text += " (legacy)"
        return text

    @classmethod
    def human(cls, user: str) -> Editor:
        """Return the editor for a person labeling on their own.

        Args:
            user: The person's editor name.
        """
        return cls(user)

    @classmethod
    def agent_for(cls, *, agent: str, user: str) -> Editor:
        """Return the editor for an agent labeling on a person's behalf.

        Args:
            agent: The agent's name.
            user: The person the agent acts for.
        """
        return cls(user, agent=agent)

    @classmethod
    def from_environment(
        cls,
        *,
        user: str | None = None,
        agent: str | None = None,
        store_user: str | None = None,
    ) -> Editor:
        """Resolve the current editor in the one documented order.

        The person is the first of: ``user``; the ``JABS_EDITOR`` environment variable;
        ``store_user``, the labeler ID confirmed for an external store; the *Labeler name*
        preference; the OS user name; and ``"unknown"``. The agent is ``agent``, or else
        the ``JABS_AGENT`` environment variable.

        Args:
            user: An explicit person, such as a CLI ``--editor`` option.
            agent: An explicit agent, such as a CLI ``--agent`` option.
            store_user: The labeler ID confirmed for an external label store.

        Returns:
            The editor.

        Raises:
            ValueError: If an explicit or configured name is invalid.
        """
        resolved_user = resolve_editor_name(user=user, store_user=store_user)
        resolved_agent = agent if agent is not None else (os.environ.get(AGENT_ENV_VAR) or None)
        return cls(resolved_user, agent=resolved_agent)


UNKNOWN_EDITOR: Final = Editor("unknown")
"""The editor of labels whose author nobody recorded."""


def resolve_editor_name(*, user: str | None = None, store_user: str | None = None) -> str:
    """Resolve the current person's editor name, without an agent.

    Args:
        user: An explicit name, which wins.
        store_user: The labeler ID confirmed for an external label store.

    Returns:
        The first valid name in the order described by :meth:`Editor.from_environment`.

    Raises:
        ValueError: If ``user`` or ``JABS_EDITOR`` is set but invalid.
    """
    if user is not None:
        if not is_valid_editor_name(user):
            raise ValueError(f"invalid editor name: {user!r}")
        return user
    env_user = os.environ.get(EDITOR_ENV_VAR)
    if env_user:
        if not is_valid_editor_name(env_user):
            raise ValueError(f"{EDITOR_ENV_VAR} is not a valid editor name: {env_user!r}")
        return env_user
    if store_user is not None and is_valid_editor_name(store_user):
        return store_user
    preference = read_labeler_name()
    if preference is not None:
        return preference
    try:
        os_user = getpass.getuser()
    except Exception:  # getpass raises a variety of errors when no name can be found
        os_user = None
    if is_valid_editor_name(os_user):
        return os_user
    return UNKNOWN_EDITOR.user


@dataclass(frozen=True, slots=True)
class TrackKey:
    """One track of a video's labels: a behavior for one identity."""

    behavior: str
    identity: int

    def __post_init__(self) -> None:
        """Make the identity a plain int: JSON cannot hold NumPy's."""
        object.__setattr__(self, "identity", _plain_int(self.identity))


@dataclass(frozen=True, slots=True)
class LabelRun:
    """A maximal span of one track's frames sharing a value and an editor.

    Attributes:
        behavior: The behavior.
        identity: The identity index.
        start: The first frame, inclusive.
        end: The last frame, inclusive.
        value: The label. NONE only for a cleared run, which is returned only on request.
        editor: Who set the label or, for a cleared run, who cleared it.
    """

    behavior: str
    identity: int
    start: int
    end: int
    value: LabelValue
    editor: Editor

    @property
    def cleared(self) -> bool:
        """Whether the run marks frames whose label was removed."""
        return self.value is LabelValue.NONE

    @property
    def length(self) -> int:
        """The number of frames in the run."""
        return self.end - self.start + 1


@dataclass(frozen=True, slots=True)
class Bout:
    """A maximal span of one track's frames sharing a value, whatever their editors.

    Bouts are what format 1 blocks were, so counts and durations computed from them match.

    Attributes:
        behavior: The behavior.
        identity: The identity index.
        start: The first frame, inclusive.
        end: The last frame, inclusive.
        value: The label. NONE only for a cleared span passed to a remap.
        editors: The editors of the frames in the bout.
    """

    behavior: str
    identity: int
    start: int
    end: int
    value: LabelValue
    editors: frozenset[Editor]

    @property
    def mixed(self) -> bool:
        """Whether more than one person or agent set the bout's frames.

        A person's confirmed proposal beside their own label is not mixed.
        """
        return len({(e.user, e.agent) for e in self.editors}) > 1

    @property
    def length(self) -> int:
        """The number of frames in the bout."""
        return self.end - self.start + 1


class EditOp(enum.StrEnum):
    """The kind of a :class:`LabelEdit`."""

    SET = "set"
    CLEAR = "clear"
    CONFIRM = "confirm"
    """Re-stamp existing labels without changing them. People only."""


@dataclass(frozen=True, slots=True)
class LabelEdit:
    """One edit, as data. Agents and MCP tools send batches of these.

    Attributes:
        op: What to do: an ``EditOp``, or its value, such as ``"clear"``.
        behavior: The behavior.
        identity: The identity index.
        start: The first frame, inclusive.
        end: The last frame, inclusive.
        value: The label to set; required for SET and not allowed otherwise.
    """

    op: EditOp
    behavior: str
    identity: int
    start: int
    end: int
    value: LabelValue | None = None

    def __post_init__(self) -> None:
        """Turn plain strings and numbers into the types the document compares with.

        Raises:
            ValueError: If ``op`` or ``value`` is neither.
        """
        object.__setattr__(self, "op", EditOp(self.op))
        if self.value is not None:
            object.__setattr__(self, "value", LabelValue(self.value))
        for name in ("identity", "start", "end"):
            object.__setattr__(self, name, _plain_int(getattr(self, name)))

    def to_dict(self) -> dict[str, Any]:
        """Return the edit as a JSON-ready dict."""
        data: dict[str, Any] = {
            "op": self.op.value,
            "behavior": self.behavior,
            "identity": self.identity,
            "start": self.start,
            "end": self.end,
        }
        if self.value is not None:
            data["value"] = _VALUE_NAMES[self.value]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LabelEdit:
        """Read an edit from a dict.

        ``value`` is ``"behavior"`` or ``"not-behavior"`` (or the matching integer). Keys
        other than the edit's own, such as ``video``, are ignored.

        Args:
            data: The edit.

        Raises:
            ValueError: If a key is missing or has the wrong type.
        """
        try:
            op = EditOp(data["op"])
            behavior = data["behavior"]
            identity = data["identity"]
            start = data["start"]
            end = data["end"]
        except KeyError as e:
            raise ValueError(f"edit is missing {e.args[0]!r}") from None
        if not isinstance(behavior, str) or not behavior:
            raise ValueError(f"edit has an invalid behavior: {behavior!r}")
        for name, number in (("identity", identity), ("start", start), ("end", end)):
            if not _is_int(number):
                raise ValueError(f"edit's {name} is not an integer: {number!r}")
        raw_value = data.get("value")
        value: LabelValue | None = None
        if raw_value is not None:
            value = _parse_value(raw_value)
        return cls(op, behavior, identity, start, end, value)


_VALUE_NAMES: Final = {
    LabelValue.BEHAVIOR: "behavior",
    LabelValue.NOT_BEHAVIOR: "not-behavior",
    LabelValue.NONE: "none",
}


def _parse_value(raw: object) -> LabelValue:
    """Read a label value given by name or number."""
    if isinstance(raw, str):
        for value, name in _VALUE_NAMES.items():
            if raw.lower().replace("_", "-") == name:
                return value
    elif _is_int(raw):
        try:
            return LabelValue(raw)
        except ValueError:
            pass
    raise ValueError(f"invalid label value: {raw!r}")


def _is_int(value: object) -> bool:
    """Return True for an int that is not a bool."""
    return isinstance(value, int | np.integer) and not isinstance(value, bool | np.bool_)


@dataclass(frozen=True, slots=True)
class EditResult:
    """What an edit did.

    Attributes:
        frames_changed: Frames whose value or attribution changed.
        frames_skipped: Frames a person labeled, which an agent's write left alone.
        annotations_deleted: Timeline annotations deleted (``remove_where`` only).
    """

    frames_changed: int = 0
    frames_skipped: int = 0
    annotations_deleted: int = 0

    def __add__(self, other: EditResult) -> EditResult:
        """Return the sum of two results."""
        return EditResult(
            self.frames_changed + other.frames_changed,
            self.frames_skipped + other.frames_skipped,
            self.annotations_deleted + other.annotations_deleted,
        )

    def to_dict(self) -> dict[str, int]:
        """Return the result as a JSON-ready dict."""
        return {
            "frames_changed": self.frames_changed,
            "frames_skipped": self.frames_skipped,
            "annotations_deleted": self.annotations_deleted,
        }


@dataclass(frozen=True, slots=True)
class TimelineAnnotation:
    """A tagged span of a video, for one identity or the whole video.

    Attributes:
        id: The annotation's id: any non-empty string, which JABS makes a UUID.
        start: The first frame, inclusive.
        end: The last frame, inclusive.
        tag: The tag.
        color: The color it is drawn in, such as ``"#FF0000"``.
        identity: The identity index, or None for an annotation of the whole video.
        description: Free text, or None.
        extras: Fields from other tools that JABS keeps but does not use, or None.
        editor: Who made or last edited the annotation. A document sets it on every write,
            so the value passed to an edit is ignored.
    """

    id: str
    start: int
    end: int
    tag: str
    color: str
    identity: int | None = None
    description: str | None = None
    extras: Mapping[str, Any] | None = field(default=None)
    editor: Editor = UNKNOWN_EDITOR

    def __post_init__(self) -> None:
        """Check the fields, and give them the form they have when read from a label file.

        So an annotation equals itself after a save, and changing the ``extras`` that were
        passed in does not change it.

        Raises:
            ValueError: If a field is invalid, or a label file could not hold it.
        """
        for name in ("identity", "start", "end"):
            object.__setattr__(self, name, _plain_int(getattr(self, name)))
        if not isinstance(self.id, str) or not self.id:
            raise ValueError(f"annotation id must be a non-empty string, not {self.id!r}")
        if not (_is_int(self.start) and _is_int(self.end)) or not 0 <= self.start <= self.end:
            raise ValueError(f"invalid annotation frames: {self.start!r}-{self.end!r}")
        if self.identity is not None and (not _is_int(self.identity) or self.identity < 0):
            raise ValueError(f"invalid annotation identity: {self.identity!r}")
        if not isinstance(self.tag, str) or not self.tag:
            raise ValueError(f"annotation tag must be a non-empty string, not {self.tag!r}")
        if not isinstance(self.color, str):
            raise ValueError(f"annotation color must be a string, not {self.color!r}")
        if self.description is not None and not isinstance(self.description, str):
            raise ValueError(f"annotation description must be a string: {self.description!r}")
        for name in ("id", "tag", "color", "description"):
            text = getattr(self, name)
            if text is not None and not is_storable_text(text):
                raise ValueError(f"annotation {name} is not valid Unicode: {text!r}")
        if self.extras is not None:
            extras = json_value(self.extras, "annotation extras")
            if not isinstance(extras, dict):
                raise ValueError(f"annotation extras must be a mapping: {self.extras!r}")
            object.__setattr__(self, "extras", extras or None)

    def same_content(self, other: TimelineAnnotation) -> bool:
        """Return whether two annotations are equal apart from their editors."""
        return (
            self.id,
            self.start,
            self.end,
            self.tag,
            self.color,
            self.identity,
            self.description,
            self.extras,
        ) == (
            other.id,
            other.start,
            other.end,
            other.tag,
            other.color,
            other.identity,
            other.description,
            other.extras,
        )


def is_generated_annotation_id(annotation_id: str) -> bool:
    """Return whether an id was made for a format 1 annotation that had none.

    Reading format 1 gives such an annotation a version 5 UUID, made from its fields. The ids
    JABS gives new annotations are random, version 4.
    """
    try:
        return uuid.UUID(annotation_id).version == 5
    except ValueError:
        return False


def same_annotation(a: TimelineAnnotation, b: TimelineAnnotation) -> bool:
    """Return whether two projects' annotations are the same one, for a project merge.

    They are if they have the same id. An id made for an annotation that had none changes
    with every field, so one with such an id is also the same as another on the same frames
    with the same tag and identity.
    """
    if a.id == b.id:
        return True
    if not (is_generated_annotation_id(a.id) or is_generated_annotation_id(b.id)):
        return False
    return (a.start, a.end, a.tag.casefold(), a.identity) == (
        b.start,
        b.end,
        b.tag.casefold(),
        b.identity,
    )


class LabelPatch:
    """An opaque copy of one identity's labels over some spans, from ``LabelDocument.capture``.

    It holds :class:`Editor` values rather than indices into a document's editor table,
    which are valid only for that document in memory, so a patch can be restored to the
    same video loaded again.
    """

    __slots__ = ("_editors", "_identity", "_scope", "_spans", "_tracks")

    def __init__(
        self,
        identity: int,
        spans: tuple[tuple[int, int], ...],
        editors: tuple[Editor, ...],
        tracks: Mapping[str, tuple[tuple[npt.NDArray[np.int8], npt.NDArray[np.int16]], ...]],
        scope: frozenset[str] | None = None,
    ) -> None:
        self._identity = identity
        self._spans = spans
        self._editors = editors
        self._tracks = dict(tracks)
        self._scope = scope

    @property
    def scope(self) -> frozenset[str] | None:
        """The behaviors the patch was captured for, or None for every behavior."""
        return self._scope

    def covers(self, behavior: str) -> bool:
        """Return whether restoring the patch puts a behavior's labels back."""
        return self._scope is None or behavior in self._scope

    @property
    def identity(self) -> int:
        """The identity the patch covers."""
        return self._identity

    @property
    def spans(self) -> tuple[tuple[int, int], ...]:
        """The inclusive frame spans the patch covers."""
        return self._spans

    @property
    def behaviors(self) -> frozenset[str]:
        """The behaviors with any label or marker in the spans."""
        return frozenset(self._tracks)

    def state(
        self, behavior: str, span_index: int
    ) -> tuple[npt.NDArray[np.int8], list[Editor | None]]:
        """Return one behavior's values and editors over one span.

        A behavior the patch does not hold reads as never labeled.

        Args:
            behavior: The behavior.
            span_index: The index of the span in :attr:`spans`.

        Returns:
            The values, and the editor of each frame (None where never labeled).
        """
        start, end = self._spans[span_index]
        track = self._tracks.get(behavior)
        if track is None:
            length = end - start + 1
            return np.full(length, LabelValue.NONE, dtype=np.int8), [None] * length
        values, codes = track[span_index]
        return values.copy(), [None if c < 0 else self._editors[c] for c in codes]
