"""Builders for single-identity pose files and QC inputs."""

from pathlib import Path

import numpy as np
import numpy.typing as npt

from jabs.io.internal.pose_file import write_pose_file
from jabs.io.internal.pose_file.qc import FecalBoli, QCInput
from jabs.io.internal.pose_file.types import Component, PoseFile, VideoInfo

from ..conftest import MOUSE12, build_sample_pose_file

KEYPOINTS = 12

# A 400-pixel square arena, its corners deliberately out of order.
ARENA = np.array([[100, 100], [500, 500], [500, 100], [100, 500]], dtype=np.float64)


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
    corners: npt.NDArray[np.float64] | None = None,
    fecal_boli: FecalBoli | None = None,
    frame_count: int | None = None,
    points: npt.NDArray[np.float32] | None = None,
    skeleton: str | None = "jabs.mouse12",
    points_skeleton: str | None = "jabs.mouse12",
) -> QCInput:
    """Build a QC input around a ``(frame, keypoint)`` confidence array.

    ``corners`` defaults to the first ``corner_count`` points of :data:`ARENA`,
    and ``frame_count`` to the confidence's length. ``points`` are identity 0's
    ``(frame, keypoint, 2)`` ``(x, y)`` pose points, and ``skeleton`` is
    recorded only when there is confidence, ``points_skeleton`` only when there
    are points.
    """
    if frame_count is None:
        frame_count = 0 if confidence is None else confidence.shape[0]
    return QCInput(
        frame_count=frame_count,
        fps=fps,
        keypoints=tuple(MOUSE12.body_parts) if confidence is not None else (),
        confidence=confidence,
        point_valid=point_valid,
        corners=ARENA[:corner_count] if corners is None else corners,
        fecal_boli=fecal_boli,
        skeleton=skeleton if confidence is not None else None,
        points=points,
        points_skeleton=points_skeleton if points is not None else None,
    )


def fecal_boli(samples: list[list[tuple[float, float]]], interval: int = 1800) -> FecalBoli:
    """Build fecal-boli detections sampled on frames 1799, 3599, ... at ``interval``.

    Args:
        samples: Each sample's detections as ``(x, y)`` points.
        interval: Frames between samples.

    Returns:
        The detections, padded with zeros past each sample's count.
    """
    width = max((len(sample) for sample in samples), default=0)
    points = np.zeros((len(samples), width, 2), dtype=np.float64)
    for i, sample in enumerate(samples):
        if sample:
            points[i, : len(sample)] = sample
    return FecalBoli(
        frame_index=np.arange(1, len(samples) + 1, dtype=np.int64) * interval - 1,
        counts=np.array([len(sample) for sample in samples], dtype=np.int64),
        points=points,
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
    boli: FecalBoli | None = None,
    with_confidence: bool = True,
    coord_order: str = "xy",
    points: npt.NDArray[np.float32] | None = None,
    points_coord_order: str = "xy",
    skeleton: str = "jabs.mouse12",
) -> Path:
    """Write a pose file with confidence, point_valid and, optionally, points and corners.

    Args:
        path: Where to write it.
        frames: Number of frames.
        slots: Number of slots.
        identities: Number of identities.
        fps: The video's frame rate.
        confidence: ``(frame, slot, keypoint)`` confidence; ramps when omitted.
        point_valid: ``(frame, slot, keypoint)`` validity; all true when omitted.
        corners: ``(object, point, coord)`` corners, or None for no corners component.
        boli: Fecal-boli detections, or None for no fecal-boli components.
        with_confidence: Whether to write the confidence component at all.
        coord_order: The corners' and fecal-boli points' declared coordinate
            order; their data is written as given, so ``"yx"`` data must be
            passed in ``(y, x)``.
        points: ``(frame, slot, keypoint, coord)`` pose points, or None for no
            ``jabs.pose.points`` component.
        points_coord_order: The pose points' declared coordinate order; written
            as given, like ``coord_order``.
        skeleton: The id the pose components' skeleton is stored under.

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
            skeleton=skeleton,
            provenance="jabs.pose",
        )
    ]
    if points is not None:
        components.append(
            Component(
                id="jabs.pose.points",
                axes=("frame", "slot", "keypoint", "coord"),
                data=points,
                missing={"policy": "nan"},
                units="pixel",
                coord_order=points_coord_order,
                skeleton=skeleton,
                provenance="jabs.pose",
            )
        )
    if with_confidence:
        components.append(
            Component(
                id="jabs.pose.confidence",
                axes=("frame", "slot", "keypoint"),
                data=confidence,
                missing={"policy": "none"},
                units="unitless",
                skeleton=skeleton,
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
                coord_order=coord_order,
            )
        )
    if boli is not None:
        prefix = "jabs.dynamic_objects.fecal_boli"
        index = f"{prefix}.frame_index"
        components += [
            Component(
                id=index,
                axes=("sample",),
                data=boli.frame_index.astype(np.uint32),
                missing={"policy": "none"},
                units="frame",
                sparse_index=index,
            ),
            Component(
                id=f"{prefix}.points",
                axes=("sample", "object", "point", "coord"),
                data=boli.points[:, :, None, :].astype(np.float32),
                missing={"policy": "length", "length": f"{prefix}.counts"},
                units="pixel",
                coord_order=coord_order,
                sparse_index=index,
            ),
            Component(
                id=f"{prefix}.counts",
                axes=("sample",),
                data=boli.counts.astype(np.uint32),
                missing={"policy": "none"},
                units="unitless",
                sparse_index=index,
            ),
        ]
    pose_file = PoseFile(
        dimensions={"frame": frames, "slot": slots, "identity": identities},
        video=VideoInfo(frame_count=frames, width=800, height=800, fps=fps),
        skeletons={skeleton: MOUSE12},
        components=tuple(components),
        provenance=build_sample_pose_file().provenance,
    )
    write_pose_file(pose_file, path)
    return path
