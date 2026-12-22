"""How behavior settings map to the feature modules they turn off."""

from __future__ import annotations

from typing import Any

import pytest

from jabs.feature_extraction.feature_settings import (
    SOCIAL_MODULES,
    disabled_modules,
    has_social_columns,
    module_of,
    social_enabled,
)
from jabs.feature_extraction.landmark_features import LandmarkFeatureGroup
from jabs.feature_extraction.segmentation_features import SegmentationFeatureGroup

_SEGMENTATION = set(SegmentationFeatureGroup.module_names())
_CORNERS = set(LandmarkFeatureGroup.feature_map["corners"])
_LIXIT = set(LandmarkFeatureGroup.feature_map["lixit"])


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        (None, set()),
        ({}, set()),
        ({"social": True, "segmentation": True, "window": False}, set()),
        ({"social": False}, set(SOCIAL_MODULES)),
        ({"social": None}, set(SOCIAL_MODULES)),
        ({"social": {"_all": False}}, set(SOCIAL_MODULES)),
        ({"segmentation": False}, _SEGMENTATION),
        ({"static_objects": {"corners": False, "lixit": True}}, _CORNERS),
        ({"static_objects": {"corners": False, "lixit": False}}, _CORNERS | _LIXIT),
        ({"static_objects": {"no such object": False}}, set()),
        ({"static_objects": None}, set()),
        ({"social": False, "segmentation": False}, set(SOCIAL_MODULES) | _SEGMENTATION),
    ],
)
def test_disabled_modules(settings: dict[str, Any] | None, expected: set[str]) -> None:
    """Each setting turns off the modules of its own feature group and no others."""
    assert disabled_modules(settings) == expected


def test_huddle_features_are_social_not_segmentation() -> None:
    """Turning segmentation off keeps huddle features; turning social off drops them."""
    assert "huddle_features" not in disabled_modules({"segmentation": False})
    assert "huddle_features" in disabled_modules({"social": False})


@pytest.mark.parametrize(
    ("settings", "expected"),
    [(None, True), ({}, True), ({"social": True}, True), ({"social": False}, False)],
)
def test_social_enabled(settings: dict[str, Any] | None, expected: bool) -> None:
    """Social features are wanted unless the settings turn them off."""
    assert social_enabled(settings) is expected


def test_has_social_columns_matches_whole_module_names() -> None:
    """Only a column whose module is social counts, not one that merely starts like it."""
    assert module_of("closest_distances closest social distance") == "closest_distances"
    assert has_social_columns(["angles a", "closest_distances closest social distance"])
    assert not has_social_columns(["angles a", "closest_distances_to_wall top"])
    assert not has_social_columns([])
