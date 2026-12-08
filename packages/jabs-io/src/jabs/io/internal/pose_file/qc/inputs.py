"""Read what single-pose QC needs from a pose file."""

import dataclasses
import logging
from pathlib import Path

import numpy as np
import numpy.typing as npt

from jabs.io.internal.pose_file.reader import ComponentReader, PoseFileError

logger = logging.getLogger(__name__)

CONFIDENCE = "jabs.pose.confidence"
POINT_VALID = "jabs.pose.point_valid"
CORNERS = "jabs.static_objects.corners"


class PoseQCError(Exception):
    """Raised when a pose file is readable but outside what QC accepts."""


@dataclasses.dataclass(frozen=True)
class QCInput:
    """The data single-pose QC reads from one pose file.

    Attributes:
        frame_count: The file's ``frame`` dimension.
        fps: The video's frame rate, or None when the manifest does not know it.
        keypoints: Keypoint names, from the confidence component's skeleton;
            empty when the file has no confidence.
        confidence: Identity 0's keypoint confidence, shape ``(frame, keypoint)``,
            or None when the file has no ``jabs.pose.confidence``.
        point_valid: Identity 0's ``jabs.pose.point_valid``, shape
            ``(frame, keypoint)``, or None when the file has none.
        corner_count: The number of finite points in
            ``jabs.static_objects.corners``; 0 when the file has none.
    """

    frame_count: int
    fps: float | None
    keypoints: tuple[str, ...]
    confidence: npt.NDArray[np.float32] | None
    point_valid: npt.NDArray[np.bool_] | None
    corner_count: int


def _declares(manifest: dict, component_id: str) -> dict | None:
    """Return a component's manifest entry, or None when the file has no such component."""
    return next((spec for spec in manifest["components"] if spec["id"] == component_id), None)


def _identity_zero(reader: ComponentReader, spec: dict) -> npt.NDArray[np.generic]:
    """Read a ``frame, slot, keypoint`` component as identity 0's ``(frame, keypoint)`` array."""
    data = reader.read(spec["id"])
    axes = list(spec["axes"])
    data = np.moveaxis(
        data, [axes.index(name) for name in ("frame", "slot", "keypoint")], [0, 1, 2]
    )
    # Slot 0 is identity 0 (ADR 0002); slots past the identities hold unassigned instances.
    return data[:, 0, :]


def _corner_count(reader: ComponentReader, spec: dict | None) -> int:
    """Count the finite points in the corners component; 0 when it is absent."""
    if spec is None:
        return 0
    corners = reader.read(spec["id"])
    coord = list(spec["axes"]).index("coord")
    return int(np.isfinite(corners).all(axis=coord).sum())


def load_qc_input(path: str | Path) -> QCInput:
    """Read the components single-pose QC needs.

    Args:
        path: The pose file.

    Returns:
        The QC input. A missing confidence, point_valid or corners component is
        not an error: QC reports what the file lacks.

    Raises:
        PoseQCError: If the file does not hold exactly one identity.
        PoseFileError: If the file is not a readable ``jabs.pose-file``, or its
            confidence or point_valid does not have one row per frame and one
            column per keypoint.
        OSError: If the file cannot be opened.
        NotImplementedError: If a component's encoding cannot be decoded.
    """
    logger.info("Reading QC input from %s", path)
    with ComponentReader(path) as reader:
        manifest = reader.manifest
        identities = manifest["dimensions"]["identity"]
        if identities != 1:
            raise PoseQCError(
                f"{path}: has {identities} identities; single-pose QC needs exactly 1"
            )
        confidence_spec = _declares(manifest, CONFIDENCE)
        point_valid_spec = _declares(manifest, POINT_VALID)
        confidence = point_valid = None
        keypoints: tuple[str, ...] = ()
        if confidence_spec is not None:
            confidence = _identity_zero(reader, confidence_spec).astype(np.float32, copy=False)
            keypoints = tuple(manifest["skeletons"][confidence_spec["skeleton"]]["body_parts"])
        if point_valid_spec is not None:
            point_valid = _identity_zero(reader, point_valid_spec).astype(bool, copy=False)
        corner_count = _corner_count(reader, _declares(manifest, CORNERS))
    expected = (manifest["dimensions"]["frame"], len(keypoints))
    for name, data in ((CONFIDENCE, confidence), (POINT_VALID, point_valid)):
        # point_valid without confidence is never used, so its shape does not matter.
        if data is not None and confidence is not None and data.shape != expected:
            raise PoseFileError(
                f"{path}: {name} is {data.shape} for identity 0; expected {expected} "
                "(frames by keypoints)"
            )
    return QCInput(
        frame_count=manifest["dimensions"]["frame"],
        fps=manifest["video"]["fps"],
        keypoints=keypoints,
        confidence=confidence,
        point_valid=point_valid,
        corner_count=corner_count,
    )
