"""Tests for the editor and agent name rules."""

from __future__ import annotations

import pytest

from jabs.io.labels import (
    MAX_EDITOR_LENGTH,
    is_valid_agent_name,
    is_valid_behavior_name,
    is_valid_editor_name,
    is_valid_user_id,
)


@pytest.mark.parametrize(
    "name",
    [
        "gbeane",
        "glen.beane",
        "Glen Beane",
        "ünï",
        "日本",
        "a",
        "x" * MAX_EDITOR_LENGTH,
        "a\u00a0b",
    ],
    ids=["os-user", "dotted", "inner-space", "accents", "cjk", "one-char", "max-length", "nbsp"],
)
def test_valid_editor_names(name: str) -> None:
    """OS user names and any other plain text work as editor names, as they are."""
    assert is_valid_editor_name(name)


@pytest.mark.parametrize(
    "name",
    [
        "",
        " gbeane",
        "gbeane ",
        "\tgbeane",
        "gb\neane",
        "gb\x00eane",
        "gb\x7feane",
        "x" * (MAX_EDITOR_LENGTH + 1),
        None,
        5,
        b"gbeane",
    ],
    ids=[
        "empty",
        "leading-space",
        "trailing-space",
        "leading-tab",
        "newline",
        "nul",
        "del",
        "too-long",
        "none",
        "int",
        "bytes",
    ],
)
def test_invalid_editor_names(name: object) -> None:
    """Empty, padded, overlong, control-character and non-string names are refused."""
    assert not is_valid_editor_name(name)


def test_editor_names_are_case_sensitive_and_not_normalized() -> None:
    """Two spellings of a name are two editors: nothing is folded or normalized."""
    assert is_valid_editor_name("GBeane")
    assert is_valid_editor_name("gbeane")
    assert "GBeane" != "gbeane"


@pytest.mark.parametrize(
    "name",
    [
        "claude-code/claude-opus-5-5",
        "jabs-mcp/claude-opus-5-5",
        "bot",
        "0agent",
        "a._@+:/-b",
        "a" * 128,
    ],
    ids=["claude-code", "jabs-mcp", "plain", "digit-first", "all-punctuation", "max-length"],
)
def test_valid_agent_names(name: str) -> None:
    """Agent names follow [A-Za-z0-9][A-Za-z0-9._@+:/-]{0,127}."""
    assert is_valid_agent_name(name)


@pytest.mark.parametrize(
    "name",
    ["", "-bot", "/bot", "bot agent", "bot!", "ünï", "a" * 129, None, 3, "bot\n"],
    ids=[
        "empty",
        "dash-first",
        "slash-first",
        "space",
        "bang",
        "non-ascii",
        "too-long",
        "none",
        "int",
        "trailing-newline",
    ],
)
def test_invalid_agent_names(name: object) -> None:
    """Anything outside the agent pattern is refused."""
    assert not is_valid_agent_name(name)


def test_a_lowercase_uuid_is_a_user_id() -> None:
    """A Hub user ID is a UUID in the lowercase, hyphenated form Hub returns."""
    assert is_valid_user_id("0b6c2f9e-5f0e-4a7c-9a39-2f1b4c8f2d11")


@pytest.mark.parametrize(
    "value",
    [
        "0B6C2F9E-5F0E-4A7C-9A39-2F1B4C8F2D11",
        "0b6c2f9e5f0e4a7c9a392f1b4c8f2d11",
        "{0b6c2f9e-5f0e-4a7c-9a39-2f1b4c8f2d11}",
        "urn:uuid:0b6c2f9e-5f0e-4a7c-9a39-2f1b4c8f2d11",
        " 0b6c2f9e-5f0e-4a7c-9a39-2f1b4c8f2d11",
        "0b6c2f9e-5f0e-4a7c-9a39-2f1b4c8f2d1",
        "gbeane",
        "",
        None,
        42,
    ],
    ids=[
        "uppercase",
        "no-hyphens",
        "braces",
        "urn",
        "leading-space",
        "too-short",
        "a-name",
        "empty",
        "none",
        "int",
    ],
)
def test_other_forms_are_not_user_ids(value: object) -> None:
    """Only one spelling of a UUID is accepted, so equal IDs are equal strings."""
    assert not is_valid_user_id(value)


@pytest.mark.parametrize(
    "name",
    ["grooming", "Grooming", "None", "a b", "élan", "日本", " padded "],
    ids=["plain", "capital", "none-class", "space", "accent", "cjk", "padded"],
)
def test_valid_behavior_names(name: str) -> None:
    """Any non-empty text without control characters names a behavior."""
    assert is_valid_behavior_name(name)


@pytest.mark.parametrize(
    "name",
    ["", "\x00*", "a\nb", "tab\tbed", "g\ud800", None, 3],
    ids=["empty", "edit-marker", "newline", "tab", "lone-surrogate", "none", "int"],
)
def test_invalid_behavior_names(name: object) -> None:
    """Control characters, such as in JABS's own edit marker, and lone surrogates are refused."""
    assert not is_valid_behavior_name(name)


def test_an_editor_name_cannot_hold_a_lone_surrogate() -> None:
    """UTF-8 cannot store a lone surrogate, so a file naming it could not be saved."""
    assert not is_valid_editor_name("alice\ud800")
    assert is_valid_editor_name("alice\U0001f600")
