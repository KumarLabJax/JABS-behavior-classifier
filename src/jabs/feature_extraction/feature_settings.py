"""Which feature modules a behavior's settings turn off.

This is the one definition of how the ``social``, ``segmentation`` and ``static_objects``
settings map to feature modules. ``IdentityFeatures`` and the feature-cache readers
(``per_frame_cache``, used by BALE) both filter with it, so they agree on the columns a
behavior uses.

A feature column is named ``"<module> <feature>"``, so a column belongs to a setting when
its module does. A module belongs to the setting of the feature group that computes it:
``huddle_features`` is social, even though some of its values improve when a pose file has
segmentation, so turning segmentation off keeps it.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Mapping
from typing import Any

from .landmark_features import LandmarkFeatureGroup
from .segmentation_features import SegmentationFeatureGroup
from .social_features import SocialFeatureGroup

logger = logging.getLogger(__name__)

SOCIAL_MODULES: frozenset[str] = frozenset(SocialFeatureGroup.module_names())

# Holds each keypoint's validity rather than a measurement. Classifiers train on it, so it
# is never turned off by a setting; readers that only want measurements leave it out.
POINT_MASK_MODULE = "point_mask"

# A setting is either one on/off value, looked up here as "_all", or a dict of them.
_MODULES_BY_SETTING: dict[str, Mapping[str, Collection[str]]] = {
    "social": {"_all": SOCIAL_MODULES},
    "segmentation": {"_all": SegmentationFeatureGroup.module_names()},
    "static_objects": LandmarkFeatureGroup.feature_map,
}


def module_of(column: str) -> str:
    """Return the feature module a flat feature column belongs to.

    Args:
        column: Column name, ``"<module> <feature>"``.

    Returns:
        The module's name.
    """
    return column.split(" ", 1)[0]


def disabled_modules(settings: Mapping[str, Any] | None) -> frozenset[str]:
    """Return the feature modules that behavior settings turn off.

    Args:
        settings: Behavior settings. A setting that is absent turns nothing off, so None
            and an empty mapping keep every feature.

    Returns:
        Names of the feature modules to leave out.
    """
    disabled: set[str] = set()
    for setting, modules in _MODULES_BY_SETTING.items():
        if not settings or setting not in settings:
            continue
        value = settings[setting]
        toggles = value if isinstance(value, Mapping) else {"_all": value}
        for key, enabled in toggles.items():
            if not enabled:
                disabled.update(modules.get(key, ()))
    return frozenset(disabled)


def social_enabled(settings: Mapping[str, Any] | None) -> bool:
    """Return whether behavior settings ask for social features.

    Args:
        settings: Behavior settings, as for :func:`disabled_modules`.

    Returns:
        True unless the settings turn social features off.
    """
    return SOCIAL_MODULES.isdisjoint(disabled_modules(settings))


def has_social_columns(columns: Iterable[str]) -> bool:
    """Return whether any flat feature column belongs to a social module.

    Args:
        columns: Column names, as for :func:`module_of`.

    Returns:
        True if at least one column is a social feature.
    """
    return any(module_of(column) in SOCIAL_MODULES for column in columns)
