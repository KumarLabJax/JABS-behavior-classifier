"""Tests for the startup steps the JABS GUI entry points share."""

import ast
import logging
import os
import pathlib
from unittest import mock

import pytest

from jabs.scripts import startup


@pytest.mark.parametrize(
    ("env_value", "expected_level"),
    [
        ("DEBUG", logging.DEBUG),
        ("info", logging.INFO),
        ("Warning", logging.WARNING),
        ("ERROR", logging.ERROR),
    ],
    ids=["debug", "lowercase-info", "mixed-case-warning", "error"],
)
def test_configure_logging_uses_env_level(
    monkeypatch: pytest.MonkeyPatch, env_value: str, expected_level: int
) -> None:
    """``JABS_LOG_LEVEL`` selects the root logging level, whatever its case."""
    monkeypatch.setenv("JABS_LOG_LEVEL", env_value)
    basic_config = mock.Mock()
    monkeypatch.setattr(startup.logging, "basicConfig", basic_config)

    startup.configure_logging()

    basic_config.assert_called_once_with(level=expected_level)


def test_configure_logging_defaults_to_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no ``JABS_LOG_LEVEL`` set the root level is WARNING."""
    monkeypatch.delenv("JABS_LOG_LEVEL", raising=False)
    basic_config = mock.Mock()
    monkeypatch.setattr(startup.logging, "basicConfig", basic_config)

    startup.configure_logging()

    basic_config.assert_called_once_with(level=logging.WARNING)


def test_configure_logging_warns_on_invalid_level(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An unrecognized ``JABS_LOG_LEVEL`` falls back to WARNING and says so."""
    monkeypatch.setenv("JABS_LOG_LEVEL", "NOT_A_LEVEL")
    basic_config = mock.Mock()
    monkeypatch.setattr(startup.logging, "basicConfig", basic_config)

    with caplog.at_level(logging.WARNING, logger=startup.logger.name):
        startup.configure_logging()

    basic_config.assert_called_once_with(level=logging.WARNING)
    assert "NOT_A_LEVEL" in caplog.text


def test_configure_logging_rejects_non_level_logging_attribute(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A ``logging`` attribute that is not a level is not mistaken for one.

    ``logging.BASIC_FORMAT`` is a string, so the level lookup finds an attribute
    but not a usable level.
    """
    monkeypatch.setenv("JABS_LOG_LEVEL", "BASIC_FORMAT")
    basic_config = mock.Mock()
    monkeypatch.setattr(startup.logging, "basicConfig", basic_config)

    with caplog.at_level(logging.WARNING, logger=startup.logger.name):
        startup.configure_logging()

    basic_config.assert_called_once_with(level=logging.WARNING)
    assert "BASIC_FORMAT" in caplog.text


def test_configure_qtwebengine_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both QtWebEngine variables are set to the values JABS launches with."""
    monkeypatch.delenv("QTWEBENGINE_CHROMIUM_FLAGS", raising=False)
    monkeypatch.delenv("QT_LOGGING_RULES", raising=False)

    startup.configure_qtwebengine_environment()

    assert os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] == (
        "--disable-skia-graphite --disable-logging --log-level=3"
    )
    assert os.environ["QT_LOGGING_RULES"] == "qt.webenginecontext=false"


def test_startup_module_imports_only_stdlib() -> None:
    """The entry points rely on this module pulling in neither Qt nor jabs."""
    source = pathlib.Path(startup.__file__).read_text()
    imported: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.append(node.module)

    assert sorted(imported) == ["logging", "os"]
