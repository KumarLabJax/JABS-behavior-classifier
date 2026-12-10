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
POINTS = "jabs.pose.points"
CORNERS = "jabs.static_objects.corners"
FECAL_BOLI = "jabs.dynamic_objects.fecal_boli"


class PoseQCError(Exception):
    """Raised when a pose file is readable but outside what QC accepts."""


@dataclasses.dataclass(frozen=True)
class FecalBoli:
    """A file's fecal-boli detections, one sample per detection frame.

    Attributes:
        frame_index: The frame each sample was detected on, shape ``(sample,)``.
        counts: The number of boli in each sample, shape ``(sample,)``.
        points: Each sample's detections as ``(x, y)`` pixels, shape
            ``(sample, object, 2)``; only the first ``counts[i]`` of sample
            ``i`` are detections.
    """

    frame_index: npt.NDArray[np.int64]
    counts: npt.NDArray[np.int64]
    points: npt.NDArray[np.float64]


@dataclasses.dataclass(frozen=True)
class QCInput:
    """The data single-pose QC reads from one pose file.

    Attributes:
        frame_count: The file's ``frame`` dimension.
        fps: The video's frame rate, or None when the manifest does not know it.
        keypoints: Keypoint names, from the confidence component's skeleton;
            empty when the file has no confidence.
        confidence: Identity 0's keypoint confidence, shape ``(frame, keypoint)``,
            or None when the file has no ``jabs.pose.confidence`` or no identity.
        point_valid: Identity 0's ``jabs.pose.point_valid``, shape
            ``(frame, keypoint)``, or None when the file has none.
        corners: The finite points of ``jabs.static_objects.corners`` as
            ``(x, y)`` pixels, shape ``(point, 2)``; empty when the file has none.
        fecal_boli: The fecal-boli detections, or None when the file has none.
        skeleton: The confidence component's skeleton id, e.g. ``jabs.mouse12``,
            or None when the file has no confidence.
        points: Identity 0's ``jabs.pose.points`` as ``(x, y)`` pixels, shape
            ``(frame, keypoint, 2)``, or None when they were not asked for or the
            file has none.
        points_skeleton: The points component's skeleton id, or None when
            there are no points.
    """

    frame_count: int
    fps: float | None
    keypoints: tuple[str, ...]
    confidence: npt.NDArray[np.float32] | None
    point_valid: npt.NDArray[np.bool_] | None
    corners: npt.NDArray[np.float64]
    fecal_boli: FecalBoli | None = None
    skeleton: str | None = None
    points: npt.NDArray[np.float32] | None = None
    points_skeleton: str | None = None

    @property
    def corner_count(self) -> int:
        """The number of finite corner points."""
        return len(self.corners)


def _declares(manifest: dict, component_id: str) -> dict | None:
    """Return a component's manifest entry, or None when the file has no such component."""
    return next((spec for spec in manifest["components"] if spec["id"] == component_id), None)


def _read_ordered(
    reader: ComponentReader, spec: dict, axes: tuple[str, ...]
) -> npt.NDArray[np.generic]:
    """Read a component with its axes moved into the order given.

    Raises:
        PoseFileError: If the component lacks one of the axes.
    """
    declared = list(spec["axes"])
    if not set(axes) <= set(declared):
        raise PoseFileError(f"{spec['id']} has axes {declared}; QC needs {list(axes)}")
    data = reader.read(spec["id"])
    return np.moveaxis(data, [declared.index(name) for name in axes], list(range(len(axes))))


def _xy(points: npt.NDArray[np.generic], spec: dict) -> npt.NDArray[np.generic]:
    """Return points, last axis ``coord``, as ``(x, y)`` whatever the component's ``coord_order``."""
    return points[..., ::-1] if spec.get("coord_order") == "yx" else points


def _identity_zero(reader: ComponentReader, spec: dict) -> npt.NDArray[np.generic]:
    """Read a ``frame, slot, keypoint`` component as identity 0's ``(frame, keypoint)`` array."""
    data = _read_ordered(reader, spec, ("frame", "slot", "keypoint"))
    # Slot 0 is identity 0 (ADR 0002); slots past the identities hold unassigned instances.
    return data[:, 0, :]


def _identity_zero_points(reader: ComponentReader, spec: dict) -> npt.NDArray[np.float32]:
    """Read ``jabs.pose.points`` as identity 0's ``(frame, keypoint, 2)`` ``(x, y)`` array."""
    data = _read_ordered(reader, spec, ("frame", "slot", "keypoint", "coord"))
    return _xy(data[:, 0, :, :], spec).astype(np.float32, copy=False)


def _corners(reader: ComponentReader, spec: dict | None) -> npt.NDArray[np.float64]:
    """Return the corners component's finite points; none when it is absent."""
    if spec is None:
        return np.empty((0, 2))
    points = _xy(_read_ordered(reader, spec, ("object", "point", "coord")), spec).reshape(-1, 2)
    return points[np.isfinite(points).all(axis=1)].astype(np.float64)


def _fecal_boli(reader: ComponentReader, manifest: dict) -> FecalBoli | None:
    """Return the fecal-boli detections; None unless the file has all three components."""
    specs = [_declares(manifest, f"{FECAL_BOLI}.{part}") for part in ("frame_index", "counts")]
    points_spec = _declares(manifest, f"{FECAL_BOLI}.points")
    if points_spec is None or None in specs:
        return None
    frame_index, counts = (reader.read(spec["id"]).astype(np.int64) for spec in specs)
    points = _xy(
        _read_ordered(reader, points_spec, ("sample", "object", "point", "coord")), points_spec
    )
    # A fecal bolus is one point.
    return FecalBoli(frame_index, counts, points[:, :, 0, :].astype(np.float64))


def load_qc_input(path: str | Path, *, with_points: bool = False) -> QCInput:
    """Read the components single-pose QC needs.

    Args:
        path: The pose file.
        with_points: Also read identity 0's ``jabs.pose.points``, which the
            label candidates need. Off by default, so plain QC does not read them.

    Returns:
        The QC input. A missing confidence, point_valid, points, corners or
        fecal-boli component is not an error: QC reports what the file lacks.

    Raises:
        PoseQCError: If the file holds more than one identity. A file with no
            identity, where pose found no mouse, has no confidence.
        PoseFileError: If the file is not a readable ``jabs.pose-file``, its
            confidence, point_valid or points do not have one row per frame and
            one column per keypoint, or a component QC reads lacks an axis it needs.
        OSError: If the file cannot be opened.
        NotImplementedError: If a component's encoding cannot be decoded.
    """
    logger.info("Reading QC input from %s", path)
    with ComponentReader(path) as reader:
        manifest = reader.manifest
        identities = manifest["dimensions"]["identity"]
        if identities > 1:
            raise PoseQCError(
                f"{path}: has {identities} identities; single-pose QC needs at most 1"
            )
        # With no identity there is no identity 0 to read.
        confidence_spec = _declares(manifest, CONFIDENCE) if identities else None
        point_valid_spec = _declares(manifest, POINT_VALID) if identities else None
        points_spec = _declares(manifest, POINTS) if identities and with_points else None
        confidence = point_valid = points = None
        keypoints: tuple[str, ...] = ()
        skeleton: str | None = None
        if confidence_spec is not None:
            confidence = _identity_zero(reader, confidence_spec).astype(np.float32, copy=False)
            skeleton = confidence_spec["skeleton"]
            keypoints = tuple(manifest["skeletons"][skeleton]["body_parts"])
        if point_valid_spec is not None:
            point_valid = _identity_zero(reader, point_valid_spec).astype(bool, copy=False)
        points_skeleton: str | None = None
        if points_spec is not None:
            points = _identity_zero_points(reader, points_spec)
            points_skeleton = points_spec.get("skeleton")
        corners = _corners(reader, _declares(manifest, CORNERS))
        fecal_boli = _fecal_boli(reader, manifest)
    expected = (manifest["dimensions"]["frame"], len(keypoints))
    for name, data, shape in (
        (CONFIDENCE, confidence, expected),
        (POINT_VALID, point_valid, expected),
        (POINTS, points, (*expected, 2)),
    ):
        # point_valid or points without confidence are never used, so their
        # shape does not matter.
        if data is not None and confidence is not None and data.shape != shape:
            raise PoseFileError(
                f"{path}: {name} is {data.shape} for identity 0; expected {shape} "
                "(frames by keypoints)"
            )
    return QCInput(
        frame_count=manifest["dimensions"]["frame"],
        fps=manifest["video"]["fps"],
        keypoints=keypoints,
        confidence=confidence,
        point_valid=point_valid,
        corners=corners,
        fecal_boli=fecal_boli,
        skeleton=skeleton,
        points=points,
        points_skeleton=points_skeleton,
    )
