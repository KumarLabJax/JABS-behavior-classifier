"""Builders for single-identity pose files and QC inputs."""

from pathlib import Path

import numpy as np
import numpy.typing as npt

from jabs.io.internal.pose_file import write_pose_file
from jabs.io.internal.pose_file.qc import QCInput
from jabs.io.internal.pose_file.types import Component, PoseFile, VideoInfo

from ..conftest import MOUSE12, build_sample_pose_file

KEYPOINTS = 12


def confidence_with_losses(frames: int, lost: dict[int, int]) -> npt.NDArray[np.float32]:
    """Build ``(frame, keypoint)`` confidence of 0.9, with low confidence where asked.

    Args:
        frames: Number of frames.
        lost: For each keypoint index, how many of the first frames it is lost in.

    Returns:
        The confidence; a lost keypoint has confidence 0.1.
    """
    confidence = np.full((frames, KEYPOINTS), 0.9, dtype=np.float32)
    for keypoint, count in lost.items():
        confidence[:count, keypoint] = 0.1
    return confidence


def qc_input(
    confidence: npt.NDArray[np.float32] | None,
    *,
    point_valid: npt.NDArray[np.bool_] | None = None,
    fps: float | None = 30.0,
    corner_count: int = 4,
) -> QCInput:
    """Build a QC input around a ``(frame, keypoint)`` confidence array."""
    return QCInput(
        frame_count=0 if confidence is None else confidence.shape[0],
        fps=fps,
        keypoints=tuple(MOUSE12.body_parts) if confidence is not None else (),
        confidence=confidence,
        point_valid=point_valid,
        corner_count=corner_count,
    )


def write_single_pose(
    path: Path,
    *,
    frames: int = 6,
    slots: int = 1,
    identities: int = 1,
    fps: float | None = 30.0,
    confidence: npt.NDArray[np.float32] | None = None,
    point_valid: npt.NDArray[np.bool_] | None = None,
    corners: npt.NDArray[np.float32] | None = None,
    with_confidence: bool = True,
) -> Path:
    """Write a pose file with confidence, point_valid and, optionally, corners.

    Args:
        path: Where to write it.
        frames: Number of frames.
        slots: Number of slots.
        identities: Number of identities.
        fps: The video's frame rate.
        confidence: ``(frame, slot, keypoint)`` confidence; ramps when omitted.
        point_valid: ``(frame, slot, keypoint)`` validity; all true when omitted.
        corners: ``(object, point, coord)`` corners, or None for no corners component.
        with_confidence: Whether to write the confidence component at all.

    Returns:
        The path.
    """
    shape = (frames, slots, KEYPOINTS)
    if confidence is None:
        confidence = np.linspace(0, 1, int(np.prod(shape)), dtype=np.float32).reshape(shape)
    if point_valid is None:
        point_valid = np.ones(shape, dtype=bool)
    components = [
        Component(
            id="jabs.pose.point_valid",
            axes=("frame", "slot", "keypoint"),
            data=point_valid,
            missing={"policy": "none"},
            skeleton="jabs.mouse12",
            provenance="jabs.pose",
        )
    ]
    if with_confidence:
        components.append(
            Component(
                id="jabs.pose.confidence",
                axes=("frame", "slot", "keypoint"),
                data=confidence,
                missing={"policy": "none"},
                units="unitless",
                skeleton="jabs.mouse12",
                provenance="jabs.pose",
            )
        )
    if corners is not None:
        components.append(
            Component(
                id="jabs.static_objects.corners",
                axes=("object", "point", "coord"),
                data=corners,
                missing={"policy": "none"},
                units="pixel",
                coord_order="xy",
            )
        )
    pose_file = PoseFile(
        dimensions={"frame": frames, "slot": slots, "identity": identities},
        video=VideoInfo(frame_count=frames, width=800, height=800, fps=fps),
        skeletons={"jabs.mouse12": MOUSE12},
        components=tuple(components),
        provenance=build_sample_pose_file().provenance,
    )
    write_pose_file(pose_file, path)
    return path
