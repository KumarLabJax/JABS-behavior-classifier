"""Conversion of legacy pose files and parquet pose tables to ``jabs.pose-file``."""

import logging

from jabs.io.internal.pose_file.convert.convert import (
    ConversionReport,
    VideoOverrides,
    convert_legacy,
)
from jabs.io.internal.pose_file.convert.errors import LegacyConversionError
from jabs.io.internal.pose_file.convert.inspect import LegacyLayout, inspect_legacy
from jabs.io.internal.pose_file.convert.objects import object_components
from jabs.io.internal.pose_file.convert.parquet import (
    PARQUET_SOURCE_FORMAT,
    ParquetConversion,
    ParquetConversionError,
    convert_parquet,
    read_lixit,
)
from jabs.io.internal.pose_file.convert.plan import PlacementPlan, plan_placement
from jabs.io.internal.pose_file.convert.segmentation import segmentation_components
from jabs.io.internal.pose_file.convert.sources import legacy_external_ids, pose_components

logger = logging.getLogger(__name__)

# The revision of the converter's output. Bump it only when the converter's
# output changes for some input (different values, validity, slot placement,
# components or metadata), never for a release: JABS keys its conversion cache
# and its feature caches of converted files on it, so a bump reconverts every
# legacy file and recomputes their features.
CONVERTER_REVISION: int = 1

__all__ = [
    "CONVERTER_REVISION",
    "PARQUET_SOURCE_FORMAT",
    "ConversionReport",
    "LegacyConversionError",
    "LegacyLayout",
    "ParquetConversion",
    "ParquetConversionError",
    "PlacementPlan",
    "VideoOverrides",
    "convert_legacy",
    "convert_parquet",
    "inspect_legacy",
    "legacy_external_ids",
    "object_components",
    "plan_placement",
    "pose_components",
    "read_lixit",
    "segmentation_components",
]
