"""Tests for the ``--classifier`` default shared by the ``jabs-cli`` commands.

The ``--classifier`` options accept ``ClassifierType`` *names*, so
:func:`jabs.scripts.cli.cli.default_classifier_name` has to return a name regardless of
which classifier packages are importable in this environment.
"""

import pytest

from jabs.core.enums import ClassifierType
from jabs.scripts.cli.cli import DEFAULT_CLASSIFIER, default_classifier_name


@pytest.mark.parametrize(
    ("choices", "expected"),
    [
        ({ClassifierType.RANDOM_FOREST, ClassifierType.XGBOOST}, "xgboost"),
        ({ClassifierType.RANDOM_FOREST}, "random_forest"),
    ],
    ids=["xgboost-available", "xgboost-unavailable"],
)
def test_default_classifier_name(choices: set[ClassifierType], expected: str) -> None:
    """XGBoost is preferred; RandomForest is the fallback when it is unavailable."""
    assert default_classifier_name(choices) == expected


@pytest.mark.parametrize(
    "choices",
    [
        {ClassifierType.RANDOM_FOREST, ClassifierType.XGBOOST},
        {ClassifierType.RANDOM_FOREST},
    ],
    ids=["xgboost-available", "xgboost-unavailable"],
)
def test_default_classifier_name_is_a_valid_choice(choices: set[ClassifierType]) -> None:
    """The default must round-trip through the same lookup the commands use."""
    default = default_classifier_name(choices)
    assert default in {c.name.lower() for c in choices}
    assert ClassifierType[default.upper()] in choices


def test_module_default_is_resolvable() -> None:
    """The default computed at import time resolves in this environment."""
    assert ClassifierType[DEFAULT_CLASSIFIER.upper()] in ClassifierType
