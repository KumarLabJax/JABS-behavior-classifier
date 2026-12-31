"""Selecting labels by who set them: for training, review, papers and audits."""

from __future__ import annotations

import enum
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from .model import Editor


class AgentPolicy(enum.StrEnum):
    """Which labels to take, by whether an agent set them."""

    INCLUDE = "include"
    """People's labels and agents' proposals."""

    EXCLUDE = "exclude"
    """Only labels people created or confirmed."""

    ONLY = "only"
    """Only agents' proposals."""


@dataclass(frozen=True, slots=True)
class LabelFilter:
    """A selection of labels by provenance. A label is accepted only if it passes every field.

    Attributes:
        users: Accept only these people's labels, or None for every person. An agent's
            label belongs to the person it acted for.
        exclude_users: Reject these people's labels, and agents' labels made for them.
        agents: Whether to accept agents' unconfirmed labels; see :class:`AgentPolicy`.
        only_agents: Accept only labels these agents set, or None for no such limit. It
            rejects people's labels whatever ``agents`` says.
        exclude_agents: Reject labels these agents set, for every person.
        legacy: Whether to accept labels converted from format 1 whose author is unknown.
        exclude: Reject everything this nested filter accepts.

    Raises:
        ValueError: If ``only_agents`` is combined with ``agents=EXCLUDE``.
    """

    users: frozenset[str] | None = None
    exclude_users: frozenset[str] = frozenset()
    agents: AgentPolicy = AgentPolicy.INCLUDE
    only_agents: frozenset[str] | None = None
    exclude_agents: frozenset[str] = frozenset()
    legacy: bool = True
    exclude: LabelFilter | None = None

    def __post_init__(self) -> None:
        """Normalize the collections and check that the fields can agree."""
        object.__setattr__(self, "agents", AgentPolicy(self.agents))
        for name in ("users", "only_agents"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, frozenset):
                object.__setattr__(self, name, _names(value, name))
        for name in ("exclude_users", "exclude_agents"):
            value = getattr(self, name)
            if not isinstance(value, frozenset):
                object.__setattr__(self, name, _names(value, name))
        if self.only_agents is not None and self.agents is AgentPolicy.EXCLUDE:
            raise ValueError("only_agents selects agents' labels, which agents=EXCLUDE rejects")

    def accepts(self, editor: Editor) -> bool:
        """Return whether the filter accepts a label set by an editor."""
        if self.users is not None and editor.user not in self.users:
            return False
        if editor.user in self.exclude_users:
            return False
        if self.agents is AgentPolicy.EXCLUDE and editor.is_agent:
            return False
        if self.agents is AgentPolicy.ONLY and not editor.is_agent:
            return False
        if self.only_agents is not None and editor.agent not in self.only_agents:
            return False
        if editor.agent is not None and editor.agent in self.exclude_agents:
            return False
        if not self.legacy and editor.legacy:
            return False
        return not (self.exclude is not None and self.exclude.accepts(editor))

    @property
    def accepts_everything(self) -> bool:
        """Whether the filter accepts every label, as ``LabelFilter()`` does.

        Also true when the only restriction is a nested ``exclude`` that accepts nothing.
        """
        own = (
            self.users is None
            and not self.exclude_users
            and self.agents is AgentPolicy.INCLUDE
            and self.only_agents is None
            and not self.exclude_agents
            and self.legacy
        )
        return own and (self.exclude is None or self.exclude.accepts_nothing)

    @property
    def accepts_nothing(self) -> bool:
        """Whether the filter rejects every label, such as one with an empty ``users``."""
        return (
            self.users == frozenset()
            or self.only_agents == frozenset()
            or (self.exclude is not None and self.exclude.accepts_everything)
        )

    def describe(self) -> str:
        """Describe the filter in a few words."""
        if self.accepts_everything:
            return "all labels"
        parts: list[str] = []
        if self.users is not None:
            parts.append("only " + ", ".join(sorted(self.users)))
        if self.exclude_users:
            parts.append("not " + ", ".join(sorted(self.exclude_users)))
        if self.agents is AgentPolicy.EXCLUDE:
            parts.append("no unconfirmed AI labels")
        elif self.agents is AgentPolicy.ONLY:
            parts.append("only AI labels")
        if self.only_agents is not None:
            parts.append("only by " + ", ".join(sorted(self.only_agents)))
        if self.exclude_agents:
            parts.append("not by " + ", ".join(sorted(self.exclude_agents)))
        if not self.legacy:
            parts.append("no legacy labels")
        if self.exclude is not None:
            parts.append(f"except ({self.exclude.describe()})")
        return "; ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        """Return the filter as a JSON-ready dict, with only the fields that differ from the default."""
        data: dict[str, Any] = {}
        if self.users is not None:
            data["users"] = sorted(self.users)
        if self.exclude_users:
            data["exclude_users"] = sorted(self.exclude_users)
        if self.agents is not AgentPolicy.INCLUDE:
            data["agents"] = self.agents.value
        if self.only_agents is not None:
            data["only_agents"] = sorted(self.only_agents)
        if self.exclude_agents:
            data["exclude_agents"] = sorted(self.exclude_agents)
        if not self.legacy:
            data["legacy"] = False
        if self.exclude is not None:
            data["exclude"] = self.exclude.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LabelFilter:
        """Read a filter from the form :meth:`to_dict` writes.

        Raises:
            ValueError: If the dict holds an unknown key or a value of the wrong type.
        """
        unknown = set(data) - _FIELDS
        if unknown:
            raise ValueError(f"unknown label filter keys: {sorted(unknown)}")
        legacy = data.get("legacy", True)
        if not isinstance(legacy, bool):
            raise ValueError(f"label filter's legacy must be a bool, not {legacy!r}")
        exclude = data.get("exclude")
        if exclude is not None and not isinstance(exclude, Mapping):
            raise ValueError(f"label filter's exclude must be an object, not {exclude!r}")
        users = data.get("users")
        only_agents = data.get("only_agents")
        return cls(
            users=None if users is None else _names(users, "users"),
            exclude_users=_names(data.get("exclude_users", ()), "exclude_users"),
            agents=AgentPolicy(data.get("agents", AgentPolicy.INCLUDE.value)),
            only_agents=None if only_agents is None else _names(only_agents, "only_agents"),
            exclude_agents=_names(data.get("exclude_agents", ()), "exclude_agents"),
            legacy=legacy,
            exclude=None if exclude is None else cls.from_dict(exclude),
        )


TRAINING_FILTER = LabelFilter(agents=AgentPolicy.EXCLUDE)
"""The default selection for anything that fits or scores a model: no unconfirmed AI labels."""

_FIELDS = frozenset(
    {"users", "exclude_users", "agents", "only_agents", "exclude_agents", "legacy", "exclude"}
)


def _names(values: Iterable[str] | str, field_name: str) -> frozenset[str]:
    """Return a collection of names as a frozenset, refusing a bare string."""
    if isinstance(values, str):
        raise ValueError(
            f"label filter's {field_name} must be a collection of names, not a string"
        )
    names = frozenset(values)
    if not all(isinstance(name, str) for name in names):
        raise ValueError(f"label filter's {field_name} must hold strings")
    return names
