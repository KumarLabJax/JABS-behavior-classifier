"""The rules for editor, agent and behavior names in label files."""

from __future__ import annotations

import re
import unicodedata
from typing import Final

MAX_EDITOR_LENGTH: Final = 128
"""The longest an editor name may be, in characters."""

_AGENT_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@+:/-]{0,127}")

# control characters, and lone surrogates, which UTF-8 cannot store
_FORBIDDEN_CATEGORIES: Final = frozenset({"Cc", "Cs"})


_LONE_SURROGATE_RE: Final = re.compile("[\ud800-\udfff]")

POSE_HASH_RE: Final = re.compile(r"points-blake2b:[0-9a-f]{64}")
"""The form of the header's ``pose`` value in format 2."""


def is_storable_text(text: str) -> bool:
    """Return whether UTF-8 can hold a string, which it can't if there is a lone surrogate."""
    return _LONE_SURROGATE_RE.search(text) is None


def storable_text(text: str) -> str:
    """Return a string with each lone surrogate replaced by U+FFFD, the replacement character."""
    return _LONE_SURROGATE_RE.sub("\N{REPLACEMENT CHARACTER}", text)


def _has_forbidden_character(name: str) -> bool:
    """Return whether a name holds a control character or a lone surrogate."""
    return any(unicodedata.category(c) in _FORBIDDEN_CATEGORIES for c in name)


def is_valid_editor_name(name: object) -> bool:
    """Return whether a value can name an editor.

    An editor name is a string of 1 to :data:`MAX_EDITOR_LENGTH` characters with no control
    characters, no lone surrogates and no leading or trailing whitespace. It is case-sensitive
    and is not normalized, so OS user names work as they are.

    Args:
        name: The candidate name.

    Returns:
        True if it is a valid editor name.
    """
    if not isinstance(name, str) or not 0 < len(name) <= MAX_EDITOR_LENGTH:
        return False
    if name != name.strip():
        return False
    return not _has_forbidden_character(name)


def is_valid_behavior_name(name: object) -> bool:
    """Return whether a value can name a behavior in a label file.

    A behavior name is a non-empty string with no control characters, so a file cannot
    name a marker JABS uses internally, such as ``ALL_BEHAVIORS_EDIT_MARKER``, and no lone
    surrogates.

    Args:
        name: The candidate name.

    Returns:
        True if it is a valid behavior name.
    """
    return isinstance(name, str) and bool(name) and not _has_forbidden_character(name)


def is_valid_agent_name(name: object) -> bool:
    """Return whether a value can name an agent.

    An agent name matches ``[A-Za-z0-9][A-Za-z0-9._@+:/-]{0,127}``. The recommended form is
    ``<tool>/<model-or-version>``, such as ``claude-code/claude-opus-5-5``.

    Args:
        name: The candidate name.

    Returns:
        True if it is a valid agent name.
    """
    return isinstance(name, str) and _AGENT_RE.fullmatch(name) is not None


_USER_ID_RE: Final = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def is_valid_user_id(value: object) -> bool:
    """Return whether a value can be a Hub user ID in a label file's ``editors`` map.

    A user ID is a UUID written in lowercase, with hyphens: the form JABS Hub returns.

    Args:
        value: The candidate user ID.

    Returns:
        True if it is a valid user ID.
    """
    return isinstance(value, str) and _USER_ID_RE.fullmatch(value) is not None
