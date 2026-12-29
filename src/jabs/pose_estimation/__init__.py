"""Re-exports :mod:`jabs.io.pose_estimation`, where the pose file handlers now live.

Kept so imports written against earlier releases keep working, those of its
submodules included. Define nothing new here; import from
:mod:`jabs.io.pose_estimation` instead.
"""

import sys

from jabs.core.utils import pose_files
from jabs.io.pose_estimation import (
    MINIMUM_CONFIDENCE,
    Pose,
    PoseHashException,
    PoseMetadata,
    PoseOpenError,
    conversion_cache,
    errors,
    find_pose_file,
    get_pose_path,
    is_legacy_pose_file,
    is_pose_file,
    is_unified_pose_file,
    metadata,
    open_pose_file,
    open_unified,
    pose,
    scan_model_metadata,
    scan_pose_metadata,
    scan_raw_model_metadata,
)

# The old submodules are the new ones, so both paths name the same objects.
for _name, _module in {
    "conversion_cache": conversion_cache,
    "discovery": pose_files,
    "errors": errors,
    "metadata": metadata,
    "pose": pose,
}.items():
    sys.modules[f"{__name__}.{_name}"] = _module

__all__ = [
    "MINIMUM_CONFIDENCE",
    "Pose",
    "PoseHashException",
    "PoseMetadata",
    "PoseOpenError",
    "find_pose_file",
    "get_pose_path",
    "is_legacy_pose_file",
    "is_pose_file",
    "is_unified_pose_file",
    "open_pose_file",
    "open_unified",
    "scan_model_metadata",
    "scan_pose_metadata",
    "scan_raw_model_metadata",
]
