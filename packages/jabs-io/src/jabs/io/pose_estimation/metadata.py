"""Metadata-only reads of a pose file, unified or legacy.

The project scan needs a handful of small facts about every pose file (frame
count, identities, static objects, scale, capabilities) without loading any
keypoint data. A unified file answers from its manifest and provenance; a
legacy file from :func:`~jabs.io.internal.pose_file.convert.inspect_legacy`,
which checks shapes and attributes, plus its ``poseest`` attributes.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py

from jabs.core.enums import PoseCapability
from jabs.core.pose_protocol import parse_model_metadata
from jabs.core.utils import POSE_FILE_GLOBS, is_legacy_pose_file, is_unified_pose_file
from jabs.core.utils.static_objects import lixit_keypoint_count
from jabs.io.internal.pose_file import ComponentReader, PoseFileError
from jabs.io.internal.pose_file.convert import (
    LegacyConversionError,
    inspect_legacy,
    legacy_external_ids,
)
from jabs.io.internal.pose_file.convert.provenance import legacy_scale

from .conversion_cache import strict_conversion
from .errors import PoseOpenError
from .pose import (
    BBOX_COMPONENT,
    EXTERNAL_IDS_COMPONENT,
    STATIC_OBJECT_PREFIX,
    _last_convert_entry,
    check_manifest,
    converted_from_format,
    has_segmentation_components,
    identity_count,
    is_social,
    resolve_source_format,
)

logger = logging.getLogger(__name__)

# Where a legacy pose file keeps each identity's external name.
_LEGACY_EXTERNAL_IDS_DATASET = "poseest/external_identity_mapping"

__all__ = [
    "PoseMetadata",
    "scan_model_metadata",
    "scan_pose_metadata",
    "scan_raw_model_metadata",
]

_LIXIT = "lixit"


@dataclass(frozen=True)
class PoseMetadata:
    """What the project scan needs to know about one pose file.

    Attributes:
        frames: Number of frames.
        num_identities: Number of identities, as ``Pose`` counts them.
        static_objects: Names of the static objects, sorted; an empty lixit
            is not one.
        lixit_keypoints: Keypoints per lixit, 0 without a lixit.
        cm_per_pixel: Centimeters per pixel, or None when unknown.
        capabilities: Optional data the file provides.
        source_format: ``"pose_est_v<N>"`` or ``"jabs.pose-file"``, by the
            ``PoseLike`` rule.
    """

    frames: int
    num_identities: int
    static_objects: tuple[str, ...]
    lixit_keypoints: int
    cm_per_pixel: float | None
    capabilities: frozenset[PoseCapability]
    source_format: str


def _capabilities(
    social: bool, segmentation: bool, bounding_boxes: bool
) -> frozenset[PoseCapability]:
    """Return the capabilities for the given facts; ``social`` is :func:`is_social`'s."""
    capabilities = set()
    if social:
        capabilities.add(PoseCapability.SOCIAL)
    if segmentation:
        capabilities.add(PoseCapability.SEGMENTATION)
    if bounding_boxes:
        capabilities.add(PoseCapability.BOUNDING_BOXES)
    return frozenset(capabilities)


def _scan_unified(path: Path) -> PoseMetadata:
    """Scan a unified pose file from its manifest and provenance."""
    with ComponentReader(path) as reader:
        manifest = reader.manifest
        history = reader.read_provenance().history
    # what Pose refuses from the manifest alone, so a file the scan accepts opens
    check_manifest(manifest, path)
    convert = _last_convert_entry(history)
    converted_from = converted_from_format(convert)
    num_identities = identity_count(manifest, convert)

    component_ids = {spec["id"] for spec in manifest["components"]}
    static_objects: list[str] = []
    lixit_keypoints = 0
    for spec in manifest["components"]:
        if spec["id"].startswith(STATIC_OBJECT_PREFIX):
            name = spec["id"][len(STATIC_OBJECT_PREFIX) :]
            if name == _LIXIT and int(spec["shape"][0]) == 0:
                # an empty lixit is not a static object, as Pose has it
                continue
            static_objects.append(name)
            if name == _LIXIT:
                # (O, P, 2): keypoints per lixit is P
                lixit_keypoints = int(spec["shape"][1])

    scale = manifest["video"].get("cm_per_pixel")
    return PoseMetadata(
        frames=int(manifest["dimensions"]["frame"]),
        num_identities=num_identities,
        static_objects=tuple(sorted(static_objects)),
        lixit_keypoints=lixit_keypoints,
        cm_per_pixel=None if scale is None else float(scale),
        capabilities=_capabilities(
            is_social(path, converted_from, int(manifest["dimensions"]["slot"]), num_identities),
            has_segmentation_components(component_ids),
            BBOX_COMPONENT in component_ids,
        ),
        source_format=resolve_source_format(path, converted_from),
    )


def _scan_legacy(path: Path) -> PoseMetadata:
    """Scan a legacy pose file from its layout and ``poseest`` attributes."""
    # in the mode its conversion uses, so the scan and the converted file agree;
    # the spare segmentation rows are left to the conversion, since checking
    # them decompresses all of seg_data
    layout = inspect_legacy(path, strict=strict_conversion(), check_spare_rows=False)
    if layout.placed_by_track:
        # pose_est_v3: one identity per track slot, as its conversion has
        num_identities = layout.track_slots
    elif not layout.instance_axis:
        # pose_est_v2: the one animal
        num_identities = 1
    else:
        num_identities = layout.identity

    lixit_keypoints = 0
    with h5py.File(path, "r") as h5:
        cm_per_pixel, _, _ = legacy_scale(h5["poseest"].attrs)
        if _LIXIT in layout.static_objects:
            # shape only, no data read
            lixit_keypoints = lixit_keypoint_count(h5["static_objects"][_LIXIT].shape)

    return PoseMetadata(
        frames=layout.frames,
        num_identities=num_identities,
        static_objects=tuple(sorted(layout.static_objects)),
        lixit_keypoints=lixit_keypoints,
        cm_per_pixel=cm_per_pixel,
        capabilities=_capabilities(
            # a legacy file's name decides; the slot count is not needed
            is_social(path, None, 0, num_identities),
            layout.has_segmentation,
            layout.bbox_generated,
        ),
        source_format=resolve_source_format(path, None),
    )


def _unified_raw_model_metadata(path: Path) -> Any:
    """Return the ``model_metadata_json`` a unified file's last convert entry preserved."""
    with ComponentReader(path) as reader:
        convert = _last_convert_entry(reader.read_provenance().history)
    extra = (convert.extra or {}) if convert is not None else {}
    return extra.get("model_metadata_json")


def _legacy_raw_model_metadata(path: Path) -> Any:
    """Return a legacy file's ``poseest`` ``model_metadata_json`` attribute."""
    with h5py.File(path, "r") as h5:
        return h5["poseest"].attrs.get("model_metadata_json")


def _reason(path: Path, error: Exception) -> str:
    """Return an error's message without the ``<path>: `` prefix it may start with."""
    return str(error).removeprefix(f"{path}: ") or type(error).__name__


def scan_pose_metadata(path: Path) -> PoseMetadata:
    """Read a pose file's metadata without reading keypoint data.

    A unified ``*_pose.h5`` file is described by its manifest and provenance;
    a legacy ``*_pose_est_v<N>.h5`` file by the converter's inspection of its
    shapes and attributes, so a legacy file and its conversion scan alike
    (except ``source_format``, which follows the file's name).

    Args:
        path: The pose file the user has.

    Returns:
        Its metadata.

    Raises:
        PoseOpenError: If the name follows neither pattern, or the file cannot
            be read, is not a pose file, is malformed, or would be refused by
            the converter (in the mode :func:`strict_conversion` gives).
    """
    try:
        if is_unified_pose_file(path):
            return _scan_unified(path)
        if is_legacy_pose_file(path):
            return _scan_legacy(path)
    except (
        LegacyConversionError,
        PoseFileError,
        NotImplementedError,
        OSError,
        # a malformed manifest or attribute that passes the schema
        LookupError,
        ValueError,
    ) as error:
        raise PoseOpenError(path, _reason(path, error)) from error
    raise PoseOpenError(
        path, f"not a pose file name; expected one of {', '.join(POSE_FILE_GLOBS)}"
    )


def scan_raw_model_metadata(path: Path) -> Any:
    """Read a pose file's ``model_metadata_json`` value as stored, without parsing it.

    For a caller that must tell metadata that is absent from metadata that is
    not valid JSON, which :func:`scan_model_metadata` counts alike.

    Args:
        path: The pose file the user has.

    Returns:
        The stored value (normally a JSON string), or None when the file has none.

    Raises:
        PoseOpenError: If the name follows neither pattern, or the file cannot
            be read or is malformed.
    """
    try:
        if is_unified_pose_file(path):
            return _unified_raw_model_metadata(path)
        if is_legacy_pose_file(path):
            return _legacy_raw_model_metadata(path)
    except (PoseFileError, OSError, LookupError, ValueError) as error:
        raise PoseOpenError(path, _reason(path, error)) from error
    raise PoseOpenError(
        path, f"not a pose file name; expected one of {', '.join(POSE_FILE_GLOBS)}"
    )


def scan_model_metadata(path: Path) -> dict[str, Any] | None:
    """Read a pose file's model metadata without reading keypoint data.

    Gives what ``model_metadata`` of the opened pose gives: for a unified file,
    the metadata its conversion preserved; for a legacy file, its ``poseest``
    ``model_metadata_json`` attribute.

    Args:
        path: The pose file the user has.

    Returns:
        The parsed metadata, or None when the file has none.

    Raises:
        PoseOpenError: If the name follows neither pattern, or the file cannot
            be read or is malformed.
    """
    return parse_model_metadata(scan_raw_model_metadata(path))


def read_external_identities(path: Path) -> list[str] | None:
    """Read each identity's external name from a pose file, without loading keypoints.

    A unified ``*_pose.h5`` file keeps them in the ``jabs.identity.external_ids``
    component. A legacy ``*_pose_est_v<N>.h5`` file gives the names its conversion
    would write to that component (from ``poseest/external_identity_mapping``), in
    the mode :func:`strict_conversion` gives, so both kinds of file agree with what
    :class:`Pose` shows. A legacy file without that dataset is not inspected.

    Args:
        path: The pose file.

    Returns:
        The names, by identity index, or None when the file has none.

    Raises:
        OSError: If the file can't be read.
        PoseFileError: If a unified pose file is malformed.
        LegacyConversionError: If the converter would refuse a legacy pose file
            that has names, or one of its names is not UTF-8.
    """
    if is_unified_pose_file(path):
        with ComponentReader(path) as reader:
            component_ids = {spec["id"] for spec in reader.manifest["components"]}
            if EXTERNAL_IDS_COMPONENT not in component_ids:
                return None
            names = reader.read(EXTERNAL_IDS_COMPONENT)
            return [str(name) for name in names.tolist()]
    with h5py.File(path, "r") as pose_h5:
        if _LEGACY_EXTERNAL_IDS_DATASET not in pose_h5:
            # Most legacy files have no names. Skip the inspection, which reads
            # every embed id to count identities when a file has no centers.
            return None
    # in the mode its conversion uses, like _scan_legacy
    layout = inspect_legacy(path, strict=strict_conversion(), check_spare_rows=False)
    return legacy_external_ids(path, layout)
