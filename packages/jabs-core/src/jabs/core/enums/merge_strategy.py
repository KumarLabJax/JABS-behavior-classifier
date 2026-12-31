"""Enum for resolving frames both projects labeled when one project's labels merge into another."""

import enum


class MergeStrategy(enum.IntEnum):
    """How to resolve a frame that both the destination and the source labeled.

    A frame only one of them labeled always takes that label.
    """

    BEHAVIOR_WINS = enum.auto()
    """Behavior replaces not-behavior, whichever side it is on."""

    NOT_BEHAVIOR_WINS = enum.auto()
    """Not-behavior replaces behavior, whichever side it is on."""

    DESTINATION_WINS = enum.auto()
    """The destination's label is kept."""
