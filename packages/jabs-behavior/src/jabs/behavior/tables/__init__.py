"""jabs.behavior.tables package.

Turns one identity's binary predicted classes into the rows of a bout table
(one row per run of a class) and of a summary table (statistics in fixed-size
time bins), the tables JABS-postprocess wrote.
"""

from .bins import SUMMARY_DISTANCE_COLUMNS, bin_starts, summarize_bins
from .bouts import BOUT_DISTANCE_COLUMNS, TableColumns, identity_bouts, validate_classes
from .distances import DISTANCE_THRESHOLD_SPEED, FrameDistances, interval_sums

__all__ = [
    "BOUT_DISTANCE_COLUMNS",
    "DISTANCE_THRESHOLD_SPEED",
    "SUMMARY_DISTANCE_COLUMNS",
    "FrameDistances",
    "TableColumns",
    "bin_starts",
    "identity_bouts",
    "interval_sums",
    "summarize_bins",
    "validate_classes",
]
