"""The ``Pose`` class: JABS's pose API over one unified pose file (ADR 0002).

``Pose`` implements :class:`jabs.core.pose_protocol.PoseLike`. It holds one
:class:`~jabs.io.internal.pose_file.ComponentReader` open for its lifetime,
loads the keypoint-scale components eagerly on open, and reads segmentation
lazily in frame windows. It never loads the whole file.
"""

import hashlib
import logging
import re
import shutil
import threading
import weakref
from collections import OrderedDict
from collections.abc import Iterator
from functools import cached_property
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
import numpy.typing as npt
import shapely
from shapely.geometry.base import BaseGeometry

from jabs.core.constants import DEFAULT_FPS
from jabs.core.enums import PoseCapability
from jabs.core.pose_protocol import (
    NATIVE_SOURCE_FORMAT,
    parse_model_metadata,
    source_format_from_path,
)
from jabs.core.pose_skeleton import (
    BODY_KEYPOINTS,
    FULL_CONNECTED_SEGMENTS,
    MIN_BODY_KEYPOINTS,
    NVSN_CONNECTED_SEGMENTS,
    TAIL_KEYPOINTS,
    KeypointIndex,
)
from jabs.core.types import DynamicObjectData, SegmentationWindow
from jabs.core.utils import hash_file
from jabs.io.internal.pose_file import ComponentReader, HistoryEntry, PoseFileError
from jabs.io.internal.pose_file.convert import PARQUET_SOURCE_FORMAT

logger = logging.getLogger(__name__)

__all__ = ["Pose"]

_POINTS = "jabs.pose.points"
_POINT_VALID = "jabs.pose.point_valid"
_SLOT_OCCUPIED = "jabs.pose.slot_occupied"
_SLOT_USABLE = "jabs.pose.slot_usable"
_TRACKLET_ID = "jabs.pose.tracklet_id"
BBOX_COMPONENT = "jabs.pose.bbox"
# Each identity's external name, e.g. an RFID or ear tag.
EXTERNAL_IDS_COMPONENT = "jabs.identity.external_ids"
STATIC_OBJECT_PREFIX = "jabs.static_objects."
_DYNAMIC_PREFIX = "jabs.dynamic_objects."
_DYNAMIC_PARTS = ("frame_index", "points", "counts")
_LIXIT = "lixit"

_CONTOURS = "jabs.segmentation.contours"
_CONTOUR_COUNT = "jabs.segmentation.contour_count"
_CONTOUR_LENGTH = "jabs.segmentation.contour_length"
_EXTERNAL_FLAG = "jabs.segmentation.external_flag"
_SEGMENTATION_REQUIRED = (_CONTOURS, _CONTOUR_COUNT, _CONTOUR_LENGTH)

# Segmentation is read in windows of this many frames, aligned to multiples of
# it: the writer chunks compressed components at 300 frames, so a window is
# whole chunks. The last few windows are kept, across every slot, so walking
# the frames identity by identity does not re-read a window per identity.
_SEGMENTATION_BLOCK = 300
_SEGMENTATION_CACHE_SIZE = 8

# Frames per batch when building convex hulls; bounds the shapely points held at
# once (a whole hour of video at once needs about 4x the memory).
_HULL_CHUNK_FRAMES = 10_000

# Keypoints the Envision Hydranet (NVSN) pose lacks; when none of them is ever
# valid, the NVSN skeleton is drawn (pose_est_v5.py).
_MISSING_FROM_NVSN = (
    KeypointIndex.BASE_NECK.value,
    KeypointIndex.LEFT_FRONT_PAW.value,
    KeypointIndex.RIGHT_FRONT_PAW.value,
    KeypointIndex.CENTER_SPINE.value,
    KeypointIndex.LEFT_REAR_PAW.value,
    KeypointIndex.RIGHT_REAR_PAW.value,
    KeypointIndex.MID_TAIL.value,
)

# The convert entry's extra key a legacy v3 conversion records, whose tracks
# are its identities: v3 track ids are stored plus this offset. The converter
# writes it from the file's contents, unlike the source format, which comes
# from the legacy version attribute (the public v5 sample records 3.0).
_TRACKLET_ID_OFFSET = "tracklet_id_offset"

# One segmentation window across every slot: contours (n, S, C, P, 2),
# contour_count (n, S), contour_length (n, S, C), external_flag (n, S, C) or None.
_SegmentationBlock = tuple[
    npt.NDArray[np.int32],
    npt.NDArray[np.uint32],
    npt.NDArray[np.uint32],
    npt.NDArray[np.bool_] | None,
]


def _last_convert_entry(history: tuple[HistoryEntry, ...]) -> HistoryEntry | None:
    """Return the most recent ``convert`` history entry, or None."""
    for entry in reversed(history):
        if entry.operation == "convert":
            return entry
    return None


def converted_from_format(convert: HistoryEntry | None) -> str | None:
    """Return the source format a ``convert`` history entry names, or None.

    Args:
        convert: The file's last ``convert`` history entry, or None.

    Returns:
        The entry's ``source.format``, such as ``"pose_est_v3"``; None without one.
    """
    return (convert.source or {}).get("format") if convert is not None else None


def _convert_extra(convert: HistoryEntry | None) -> dict:
    """Return a ``convert`` history entry's ``extra``; empty without one."""
    return (convert.extra or {}) if convert is not None else {}


def tracks_are_identities(manifest: dict, convert: HistoryEntry | None) -> bool:
    """Return True when every slot of a unified file is an identity.

    That is a legacy v3 conversion: ``dimensions.identity == 0``, a
    ``jabs.pose.tracklet_id`` component, and a last ``convert`` entry that
    records the ``tracklet_id_offset`` the converter writes for a file it
    found to be ``pose_est_v3`` by its contents. Any other ``identity == 0``
    file (such as a v4+ file whose instances are all masked, which keeps its
    tracklets) has no identities.

    Args:
        manifest: The file's manifest.
        convert: The file's last ``convert`` history entry, or None.

    Returns:
        Whether the file's tracks are its identities.
    """
    component_ids = {spec["id"] for spec in manifest["components"]}
    return (
        manifest["dimensions"]["identity"] == 0
        and _TRACKLET_ID in component_ids
        and _TRACKLET_ID_OFFSET in _convert_extra(convert)
    )


def identity_count(manifest: dict, convert: HistoryEntry | None) -> int:
    """Return a unified file's number of identities.

    ``dimensions.slot`` when its tracks are its identities (see
    :func:`tracks_are_identities`), otherwise ``dimensions.identity``.

    Args:
        manifest: The file's manifest.
        convert: The file's last ``convert`` history entry, or None.

    Returns:
        The number of identities.
    """
    dimensions = manifest["dimensions"]
    if tracks_are_identities(manifest, convert):
        return int(dimensions["slot"])
    return int(dimensions["identity"])


def legacy_track_ids(tracklets: npt.NDArray[np.int64], extra: dict) -> npt.NDArray[np.int64]:
    """Return a v3 conversion's tracklet ids as the legacy file's track ids.

    The converter gives each later run of a track (one that ends and comes
    back, or skips an unoccupied frame) a new tracklet id and records it in
    ``tracklet_splits`` (``id`` and the ``from`` id it split from); every
    track id is stored plus ``tracklet_id_offset``. Both are undone here.

    Args:
        tracklets: Stored tracklet ids; only those of occupied slots mean anything.
        extra: The last ``convert`` entry's ``extra``.

    Returns:
        The legacy track ids, the same shape as ``tracklets``.
    """
    splits = extra.get("tracklet_splits") or {}
    split_ids = np.asarray(splits.get("id", ()), dtype=np.int64)
    original = tracklets
    if split_ids.size:
        # ``from`` is always an id the file had: splits do not chain
        from_ids = np.asarray(splits["from"], dtype=np.int64)
        order = np.argsort(split_ids)
        split_ids, from_ids = split_ids[order], from_ids[order]
        at = np.minimum(np.searchsorted(split_ids, tracklets), split_ids.size - 1)
        original = np.where(split_ids[at] == tracklets, from_ids[at], tracklets)
    return original - int(extra[_TRACKLET_ID_OFFSET])


def has_segmentation_components(component_ids: set[str]) -> bool:
    """Return True when the components needed to read segmentation are all present.

    Args:
        component_ids: The ids of a file's components.
    """
    return all(c in component_ids for c in _SEGMENTATION_REQUIRED)


def resolve_source_format(path: Path, converted_from: str | None) -> str:
    """Return the ``source_format`` of the pose file the user has.

    Taken from ``path``'s name; when that follows neither naming convention,
    from the convert history entry, else native.

    Args:
        path: The pose file the user has.
        converted_from: :func:`converted_from_format` of its last convert
            entry, or None (always None for a legacy file).

    Returns:
        ``"pose_est_v<N>"`` or ``"jabs.pose-file"``.
    """
    return source_format_from_path(path) or converted_from or NATIVE_SOURCE_FORMAT


def check_manifest(manifest: dict, path: Path) -> tuple[str, ...]:
    """Refuse a manifest ``Pose`` cannot read; return its points' body parts.

    Args:
        manifest: A unified file's manifest.
        path: The file, for messages.

    Returns:
        The body parts of ``jabs.pose.points``' skeleton.

    Raises:
        PoseFileError: If a required component is missing, or the points do not
            use the JABS 12-keypoint mouse skeleton.
    """
    component_ids = {spec["id"] for spec in manifest["components"]}
    missing = [c for c in (_POINTS, _POINT_VALID, _SLOT_OCCUPIED) if c not in component_ids]
    if missing:
        raise PoseFileError(f"{path}: missing required components {missing}")
    spec = next(s for s in manifest["components"] if s["id"] == _POINTS)
    skeleton = manifest.get("skeletons", {}).get(spec.get("skeleton"), {})
    body_parts = tuple(skeleton.get("body_parts", ()))
    expected = tuple(k.name for k in KeypointIndex)
    if body_parts != expected:
        raise PoseFileError(
            f"{path}: {_POINTS} uses body parts {list(body_parts)}; JABS "
            f"reads only the 12-keypoint mouse skeleton {list(expected)}"
        )
    return body_parts


# The first legacy version that can hold more than one animal: main gave every
# pose_est_v3+ file social features, whatever its identity count.
_FIRST_SOCIAL_LEGACY_VERSION = 3
_LEGACY_FORMAT_RE = re.compile(r"^pose_est_v(\d+)$")


def is_social(path: Path, converted_from: str | None, slots: int, identities: int) -> bool:
    """Return True when a pose file's format can hold more than one animal.

    That decides ``PoseCapability.SOCIAL``, independent of how many identities
    the file happens to have, as on main, where every ``pose_est_v3`` or later
    file got social features (closest distances NaN, contact count 0, group
    size 1 when it holds one mouse):

    - a file named ``*_pose_est_v<N>.h5`` (the legacy file, or ``path`` given
      as a conversion's source) is social iff ``N >= 3``;
    - otherwise a conversion's recorded ``pose_est_v<N>`` source format
      decides the same way;
    - a conversion from a parquet pose table is social: the table can hold
      several animals, and earlier releases converted it to a ``pose_est_v8``
      file;
    - otherwise (a native file, or one whose source records no version) it is
      social iff it has more than one slot or identity.

    Args:
        path: The pose file the user has.
        converted_from: :func:`converted_from_format` of its last convert
            entry, or None.
        slots: ``dimensions.slot`` (for a legacy file, any value: its name decides).
        identities: Number of identities.

    Returns:
        Whether the file is social.
    """
    for source_format in (source_format_from_path(path), converted_from):
        match = _LEGACY_FORMAT_RE.match(source_format or "")
        if match is not None:
            return int(match.group(1)) >= _FIRST_SOCIAL_LEGACY_VERSION
    if converted_from == PARQUET_SOURCE_FORMAT:
        return True
    return max(slots, identities) > 1


def _hash_points(points: npt.NDArray[np.float32]) -> str:
    """Hash identity points, as :attr:`Pose.data_hash` describes.

    The value is meant to be stored, so the rule must not change: a different rule
    needs a different prefix.

    Args:
        points: ``(F, I, K, 2)`` points as stored, NaN where there is no coordinate.

    Returns:
        ``"points-blake2b:"`` and the lowercase hex of a 256-bit BLAKE2b digest: of
        F, I and K as little-endian int64, then of the points as little-endian
        float32 in C order, with every NaN the same and -0.0 as 0.0.
    """
    # adding 0.0 makes the copy that is changed below, and turns -0.0 into 0.0
    values = points.astype("<f4", copy=False) + np.float32(0)
    values[np.isnan(values)] = np.nan
    digest = hashlib.blake2b(np.array(points.shape[:3], dtype="<i8").tobytes(), digest_size=32)
    digest.update(values.astype("<f4", copy=False).tobytes())
    return f"points-blake2b:{digest.hexdigest()}"


def _release(reader: ComponentReader, cleanup_dir: Path | None) -> None:
    """Close a Pose's reader, then remove the directory it owns, if any.

    The reader is closed first: Windows cannot delete an open file.
    """
    reader.close()
    if cleanup_dir is not None:
        shutil.rmtree(cleanup_dir, ignore_errors=True)


class Pose:
    """Read access to one video's pose, from a unified pose file.

    Implements :class:`jabs.core.pose_protocol.PoseLike`. Identities are slots
    ``0..dimensions.identity - 1``; a legacy v3 conversion (``dimensions.identity
    == 0``, ``jabs.pose.tracklet_id``, and a ``convert`` history entry recording
    a ``tracklet_id_offset``) has every slot as an identity, and its
    ``identity_to_track`` holds the legacy file's track ids. Any other
    ``dimensions.identity == 0`` file has no identities. Points are float32
    with invalid points NaN; masks are bool.

    Args:
        pose_path: The unified pose file to read.
        source_path: The file the user has, when ``pose_path`` was converted
            from it; defaults to ``pose_path``. It names ``pose_file`` and
            ``source_format``.
        source_hash: ``jabs.core.utils.hash_file`` of ``source_path``, when the
            caller already has it; computed otherwise.
        converter_revision: The converter revision that produced ``pose_path``
            from ``source_path``, or None when the file was not converted.
        cleanup_dir: A directory this ``Pose`` owns (a temporary conversion
            cache) and removes when it is closed or collected.

    Raises:
        NotAPoseFileError: If ``pose_path`` is not a unified pose file.
        PoseFileError: If the file is unreadable, disagrees with its manifest,
            lacks a required component, or does not use the JABS 12-keypoint
            mouse skeleton.
        NotImplementedError: If a component's encoding cannot be decoded.
    """

    def __init__(
        self,
        pose_path: Path,
        *,
        source_path: Path | None = None,
        source_hash: str | None = None,
        converter_revision: int | None = None,
        cleanup_dir: Path | None = None,
    ) -> None:
        self._pose_path = pose_path
        self._converter_revision = converter_revision
        self._path = source_path if source_path is not None else pose_path
        # hashed before the reader opens, so a failure here leaks no open file
        self._hash = source_hash if source_hash is not None else hash_file(self._path)
        self._reader = ComponentReader(pose_path)
        # closes the file (and removes cleanup_dir) when the Pose is closed or
        # collected; never refers to self
        self._finalizer = weakref.finalize(self, _release, self._reader, cleanup_dir)
        self._convex_hull_cache: dict[int, list[BaseGeometry | None]] = {}
        self._connected_segments: tuple[tuple[KeypointIndex, ...], ...] | None = None
        self._segmentation_cache: OrderedDict[int, _SegmentationBlock] = OrderedDict()
        # The GUI's video export reads segmentation on a worker thread from the same
        # Pose the player paints from, and every label reads it for its anchor, so the
        # cache's lookup, reorder and eviction must not interleave.
        self._segmentation_lock = threading.Lock()
        try:
            self._load()
        except BaseException:
            self.close()
            raise

    def _load(self) -> None:
        """Read the manifest, provenance and keypoint-scale components."""
        manifest = self._reader.manifest
        self._component_ids = {spec["id"] for spec in manifest["components"]}
        body_parts = check_manifest(manifest, self._pose_path)

        convert = _last_convert_entry(self._reader.read_provenance().history)
        extra = (convert.extra or {}) if convert is not None else {}
        converted_from = converted_from_format(convert)

        self._num_frames = int(manifest["dimensions"]["frame"])
        self._tracks_are_identities = tracks_are_identities(manifest, convert)
        num_identities = identity_count(manifest, convert)
        self._identities = list(range(num_identities))
        self._is_social = is_social(
            self._path, converted_from, int(manifest["dimensions"]["slot"]), num_identities
        )

        video = manifest["video"]
        self._fps: int | float = DEFAULT_FPS
        self._records_fps = video.get("fps") is not None
        if not self._records_fps:
            logger.info("%s records no fps; using %d", self._path.name, DEFAULT_FPS)
        else:
            fps = float(video["fps"])
            self._fps = int(fps) if fps.is_integer() else fps
        scale = video.get("cm_per_pixel")
        self._cm_per_pixel = None if scale is None else float(scale)

        self._load_pose(num_identities, body_parts, extra)
        self._load_objects(manifest)
        self._external_identities: list[str] | None = None
        if EXTERNAL_IDS_COMPONENT in self._component_ids:
            names = self._reader.read(EXTERNAL_IDS_COMPONENT)
            self._external_identities = [str(name) for name in names.tolist()]

        self._has_segmentation = has_segmentation_components(self._component_ids)
        self._segmentation_capacity: tuple[int, int] = (0, 0)
        if self._has_segmentation:
            spec = next(s for s in manifest["components"] if s["id"] == _CONTOURS)
            self._segmentation_capacity = (int(spec["shape"][2]), int(spec["shape"][3]))

        self._model_metadata = parse_model_metadata(extra.get("model_metadata_json"))
        self._source_format = resolve_source_format(self._path, converted_from)

    def _load_pose(self, num_identities: int, body_parts: tuple[str, ...], extra: dict) -> None:
        """Read points, validity, presence, tracks and boxes for the identity slots.

        ``extra`` is the last ``convert`` entry's, which maps a v3
        conversion's tracklets back to the legacy track ids.
        """
        identity_slots = slice(0, num_identities)
        # identity-major copies, so one identity's frames are contiguous
        valid = np.ascontiguousarray(
            self._reader.read(_POINT_VALID)[:, identity_slots].astype(bool).transpose(1, 0, 2)
        )
        points = self._reader.read(_POINTS)[:, identity_slots].astype(np.float32)
        points = np.ascontiguousarray(points.transpose(1, 0, 2, 3))
        points[~valid] = np.nan
        self._points = points
        self._point_mask = valid

        if _SLOT_USABLE in self._component_ids:
            usable = self._reader.read(_SLOT_USABLE)[:, identity_slots].astype(bool).T
        else:
            body = [i for i, name in enumerate(body_parts) if name not in TAIL_KEYPOINTS]
            usable = valid[..., body].sum(axis=-1) >= MIN_BODY_KEYPOINTS
        self._identity_mask = np.ascontiguousarray(usable)

        self._identity_to_track: npt.NDArray[np.int32] | None = None
        if self._tracks_are_identities:
            occupied = self._reader.read(_SLOT_OCCUPIED)[:, identity_slots].astype(bool)
            tracklets = self._reader.read(_TRACKLET_ID)[:, identity_slots].astype(np.int64)
            # an unoccupied slot has no track: tracklet 0 means none
            tracks = legacy_track_ids(tracklets, extra)
            self._identity_to_track = np.ascontiguousarray(
                np.where(occupied, tracks, -1).T.astype(np.int32)
            )

        self._bboxes: npt.NDArray[np.float32] | None = None
        if BBOX_COMPONENT in self._component_ids:
            boxes = self._reader.read(BBOX_COMPONENT)[:, identity_slots].astype(np.float32)
            self._bboxes = np.ascontiguousarray(boxes.transpose(1, 0, 2, 3))

    def _load_objects(self, manifest: dict) -> None:
        """Read static and dynamic objects; a lixit with no objects is not one."""
        self._static_objects: dict[str, npt.NDArray[np.float32]] = {}
        self._lixit_keypoints = 0
        dynamic_names: list[str] = []
        for spec in manifest["components"]:
            component_id = spec["id"]
            if component_id.startswith(STATIC_OBJECT_PREFIX):
                name = component_id[len(STATIC_OBJECT_PREFIX) :]
                if name == _LIXIT and int(spec["shape"][0]) == 0:
                    # no lixit, as the legacy readers and the converter have it
                    continue
                data = self._reader.read(component_id).astype(np.float32)
                if name == _LIXIT:
                    self._lixit_keypoints = int(data.shape[1])
                self._static_objects[name] = data[:, 0] if data.shape[1] == 1 else data
            elif component_id.startswith(_DYNAMIC_PREFIX):
                name = component_id[len(_DYNAMIC_PREFIX) :].rsplit(".", 1)[0]
                if name not in dynamic_names:
                    dynamic_names.append(name)

        self._dynamic_objects: dict[str, DynamicObjectData] = {}
        for name in dynamic_names:
            ids = {part: f"{_DYNAMIC_PREFIX}{name}.{part}" for part in _DYNAMIC_PARTS}
            absent = [i for i in ids.values() if i not in self._component_ids]
            if absent:
                logger.warning("Dynamic object %r is missing %s; skipping it", name, absent)
                continue
            self._dynamic_objects[name] = DynamicObjectData(
                points=self._reader.read(ids["points"]).astype(np.float64),
                counts=self._reader.read(ids["counts"]).astype(np.int64),
                sample_indices=self._reader.read(ids["frame_index"]).astype(np.int64),
            )

    def close(self) -> None:
        """Close the pose file; a no-op when already closed.

        Eagerly loaded data stays readable; segmentation does not.
        """
        # under the lock, so a segmentation read on another thread finishes first
        with self._segmentation_lock:
            self._finalizer()
            self._segmentation_cache.clear()

    def __enter__(self) -> "Pose":
        """Return self, for use as a context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Call :meth:`close`."""
        self.close()

    # -- metadata ---------------------------------------------------------

    @property
    def num_frames(self) -> int:
        """Number of frames."""
        return self._num_frames

    @property
    def identities(self) -> list[int]:
        """Identity indexes, ``0..num_identities-1``."""
        return self._identities

    @property
    def num_identities(self) -> int:
        """Number of identities."""
        return len(self._identities)

    @property
    def cm_per_pixel(self) -> float | None:
        """Centimeters per pixel from the manifest, or None when unknown."""
        return self._cm_per_pixel

    @property
    def fps(self) -> int | float:
        """The manifest's ``video.fps``, 30 when absent; an int when whole."""
        return self._fps

    @property
    def records_fps(self) -> bool:
        """False when the file records no frame rate, so :attr:`fps` is the default."""
        return self._records_fps

    @property
    def pose_file(self) -> Path:
        """Path of the pose file the user has (the legacy file for a conversion)."""
        return self._path

    @property
    def hash(self) -> str:
        """Hash of :attr:`pose_file`."""
        return self._hash

    @cached_property
    def data_hash(self) -> str:
        """Hash of the pose itself: the coordinates of each identity in each frame.

        Unlike :attr:`hash`, it is the same for two files that hold the same pose, such
        as two conversions of one file made at different times, or a legacy file and its
        conversion. A label made on one of them is on the same animal in the other.

        Nothing else in the file counts: not confidence and point validity, which slots
        are usable, bounding boxes, segmentation, objects, external identities, scale or
        metadata. So the two files can differ in :meth:`identity_mask`, which decides the
        frames whose labels are used, and in their features. Do not use this hash to tell
        whether either is up to date.

        Read from the file on first use, so the pose must be open then.
        """
        points = self._reader.read(_POINTS)[:, : self.num_identities]
        return _hash_points(points)

    @property
    def converter_revision(self) -> int | None:
        """Converter revision of a converted legacy file; None for a unified file."""
        return self._converter_revision

    @property
    def source_format(self) -> str:
        """``"pose_est_v<N>"`` for a legacy source, ``"jabs.pose-file"`` for native.

        Taken from :attr:`pose_file`'s name; when that follows neither naming
        convention, from the convert history entry, else native.
        """
        return self._source_format

    @property
    def model_metadata(self) -> dict[str, Any] | None:
        """The convert entry's preserved ``model_metadata_json``, parsed; None when absent."""
        return self._model_metadata

    @property
    def identity_to_track(self) -> npt.NDArray[np.int32] | None:
        """``(I, F)`` int32 track ids, -1 where a slot is unoccupied.

        Only a file whose identities are tracks (``dimensions.identity == 0``
        with ``jabs.pose.tracklet_id``, a v3 conversion) has one; None otherwise.
        """
        return self._identity_to_track

    @property
    def external_identities(self) -> list[str] | None:
        """External identity names indexed by identity, or None."""
        return self._external_identities

    @property
    def static_objects(self) -> dict[str, npt.NDArray[np.float32]]:
        """Static object name to float32 xy points: ``(O, P, 2)``, ``(O, 2)`` when P == 1."""
        return self._static_objects

    @property
    def num_lixit_keypoints(self) -> int:
        """Keypoints per lixit, 0 without a lixit."""
        return self._lixit_keypoints

    @property
    def dynamic_objects(self) -> dict[str, DynamicObjectData]:
        """Dynamic object name to its data; empty when the file has none."""
        return self._dynamic_objects

    def get_dynamic_object(self, name: str) -> DynamicObjectData | None:
        """Return the named dynamic object, or None when absent.

        Args:
            name: Dynamic object name, e.g. ``"fecal_boli"``.
        """
        return self._dynamic_objects.get(name)

    def has_static_object(self, name: str) -> bool:
        """Return True when the file has the named static object.

        Args:
            name: Static object name, e.g. ``"lixit"``.
        """
        return name in self._static_objects

    @property
    def capabilities(self) -> frozenset[PoseCapability]:
        """Optional data the file provides.

        ``SOCIAL`` iff its format can hold more than one animal (see
        :func:`is_social`), ``SEGMENTATION`` iff it has segmentation contours,
        ``BOUNDING_BOXES`` iff it has bounding boxes.
        """
        capabilities = set()
        if self.has_social:
            capabilities.add(PoseCapability.SOCIAL)
        if self.has_segmentation:
            capabilities.add(PoseCapability.SEGMENTATION)
        if self.has_bounding_boxes:
            capabilities.add(PoseCapability.BOUNDING_BOXES)
        return frozenset(capabilities)

    @property
    def has_social(self) -> bool:
        """True when the file's format can hold more than one animal (see :func:`is_social`)."""
        return self._is_social

    @property
    def has_segmentation(self) -> bool:
        """True when the file has segmentation contours."""
        return self._has_segmentation

    @property
    def has_bounding_boxes(self) -> bool:
        """True when the file has bounding boxes."""
        return self._bboxes is not None

    # -- points -----------------------------------------------------------

    def _check_identity(self, identity: int) -> None:
        """Raise ValueError when ``identity`` is not one of :attr:`identities`."""
        if not 0 <= identity < self.num_identities:
            raise ValueError(f"identity {identity} out of range (0 to {self.num_identities - 1})")

    def get_points(
        self, frame_index: int, identity: int, scale: float | None = None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]] | tuple[None, None]:
        """Return one frame's points and point mask for an identity.

        Args:
            frame_index: Frame index.
            identity: Identity index.
            scale: Optional factor applied to the points (e.g. ``cm_per_pixel``).

        Returns:
            ``(K, 2)`` points, NaN where invalid, and the ``(K,)`` point mask,
            or ``(None, None)`` when the identity is absent from the frame.
        """
        if not self._identity_mask[identity, frame_index]:
            return None, None
        points = self._points[identity, frame_index]
        if scale is not None:
            points = points * scale
        return points, self._point_mask[identity, frame_index]

    def get_identity_poses(
        self, identity: int, scale: float | None = None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
        """Return all points and point masks for an identity.

        Args:
            identity: Identity index.
            scale: Optional factor applied to the points (e.g. ``cm_per_pixel``).

        Returns:
            ``(F, K, 2)`` float32 points, NaN where invalid, and the ``(F, K)``
            point mask.
        """
        points = self._points[identity]
        if scale is not None:
            points = points * scale
        return points, self._point_mask[identity]

    def get_identity_point_mask(self, identity: int) -> npt.NDArray[np.bool_]:
        """Return the ``(F, K)`` point mask for an identity.

        Args:
            identity: Identity index.
        """
        return self._point_mask[identity]

    def identity_mask(self, identity: int) -> npt.NDArray[np.bool_]:
        """Return the ``(F,)`` bool mask of frames where the identity is present.

        Presence is ``jabs.pose.slot_usable`` when the file has it, else at
        least three valid keypoints other than the tail ones.

        Args:
            identity: Identity index.
        """
        return self._identity_mask[identity]

    def get_reduced_point_mask(self) -> npt.NDArray[np.bool_]:
        """Return a ``(K,)`` bool mask of keypoints valid for any identity in any frame."""
        return np.any(self._point_mask, axis=(0, 1))

    def get_connected_segments(self) -> tuple[tuple[KeypointIndex, ...], ...]:
        """Return the keypoint segments to draw the skeleton with.

        The NVSN segments when none of the keypoints NVSN pose lacks is ever
        valid, the full segments otherwise.
        """
        if self._connected_segments is None:
            reduced = self.get_reduced_point_mask()
            self._connected_segments = (
                FULL_CONNECTED_SEGMENTS
                if np.any(reduced[list(_MISSING_FROM_NVSN)])
                else NVSN_CONNECTED_SEGMENTS
            )
        return self._connected_segments

    def get_bounding_boxes(self, identity: int) -> npt.NDArray[np.float32] | None:
        """Return the ``(F, 2, 2)`` bounding boxes of an identity, or None.

        Args:
            identity: Identity index.

        Returns:
            ``[[upper_left_x, upper_left_y], [lower_right_x, lower_right_y]]``
            per frame, or None when the file has no bounding boxes.

        Raises:
            ValueError: If the identity is out of range.
        """
        if self._bboxes is None:
            return None
        self._check_identity(identity)
        return self._bboxes[identity]

    def identity_index_to_display(self, identity_index: int) -> str:
        """Return the display name of an identity.

        Args:
            identity_index: Identity index.

        Returns:
            The external identity name when there is one, else the index.
        """
        if self.external_identities and 0 <= identity_index < len(self.external_identities):
            return self.external_identities[identity_index]
        return str(identity_index)

    # -- geometry ---------------------------------------------------------

    def compute_bearing(self, points: npt.NDArray[np.floating], use_nose: bool = False) -> float:
        """Return the bearing in degrees of one frame's ``(K, 2)`` points.

        From the base of the tail to the base of the neck.

        Args:
            points: One frame's points.
            use_nose: Use the nose instead of the base of the neck, for pose
                that lacks the base of the neck.
        """
        front = KeypointIndex.NOSE if use_nose else KeypointIndex.BASE_NECK
        offset_xy = points[front.value].astype(np.float32) - points[
            KeypointIndex.BASE_TAIL.value
        ].astype(np.float32)
        return np.degrees(np.arctan2(offset_xy[1], offset_xy[0]))

    def compute_all_bearings(self, identity: int) -> npt.NDArray[np.float32]:
        """Return the ``(F,)`` float32 bearing of an identity, NaN where absent.

        Equal to :meth:`compute_bearing` of each frame's points, falling back
        to the nose when the base of the neck is never valid.

        Args:
            identity: Identity index.
        """
        use_nose = not self.get_reduced_point_mask()[KeypointIndex.BASE_NECK.value]
        if use_nose:
            logger.warning("Falling back to using nose keypoint for bearing computation")
        points, _ = self.get_identity_poses(identity)
        present = self.identity_mask(identity)
        front = KeypointIndex.NOSE if use_nose else KeypointIndex.BASE_NECK
        offset_xy = points[present, front.value].astype(np.float32) - points[
            present, KeypointIndex.BASE_TAIL.value
        ].astype(np.float32)
        bearings = np.full(self.num_frames, np.nan, dtype=np.float32)
        bearings[present] = np.degrees(np.arctan2(offset_xy[:, 1], offset_xy[:, 0]))
        return bearings

    def get_identity_convex_hulls(self, identity: int) -> list[BaseGeometry | None]:
        """Return the per-frame convex hull of an identity's body keypoints.

        Hulls use every valid keypoint except the tail ones. They are computed on
        the first call for an identity and kept in memory, since some callers ask
        for the whole list once per frame.

        Args:
            identity: Identity index.

        Returns:
            List of length F, None where there are fewer than three valid
            non-tail keypoints.
        """
        if identity in self._convex_hull_cache:
            return self._convex_hull_cache[identity]

        points, point_masks = self.get_identity_poses(identity)
        body = [keypoint.value for keypoint in BODY_KEYPOINTS]
        valid = point_masks[:, body].astype(bool)
        has_hull = valid.sum(axis=1) >= MIN_BODY_KEYPOINTS
        valid &= has_hull[:, np.newaxis]

        hulls = np.full(self.num_frames, None, dtype=object)
        for start in range(0, self.num_frames, _HULL_CHUNK_FRAMES):
            chunk = slice(start, start + _HULL_CHUNK_FRAMES)
            chunk_has_hull = has_hull[chunk]
            if not chunk_has_hull.any():
                continue
            chunk_valid = valid[chunk]
            # one multipoint per frame with a hull, numbered 0..n-1 in frame order
            group = (np.cumsum(chunk_has_hull) - 1)[np.nonzero(chunk_valid)[0]]
            body_points = shapely.points(points[chunk, body][chunk_valid])
            hulls[chunk][chunk_has_hull] = shapely.convex_hull(
                shapely.multipoints(body_points, indices=group)
            )

        convex_hulls: list[BaseGeometry | None] = hulls.tolist()
        self._convex_hull_cache[identity] = convex_hulls
        return convex_hulls

    # -- segmentation -----------------------------------------------------

    def _segmentation_block(self, block: int) -> _SegmentationBlock:
        """Return one cached 300-frame segmentation window across every slot.

        Safe to call from several threads at once.
        """
        with self._segmentation_lock:
            return self._segmentation_block_locked(block)

    def _segmentation_block_locked(self, block: int) -> _SegmentationBlock:
        """Return one segmentation window; the caller holds the segmentation lock."""
        cached = self._segmentation_cache.get(block)
        if cached is not None:
            self._segmentation_cache.move_to_end(block)
            return cached
        start = block * _SEGMENTATION_BLOCK
        frames = slice(start, min(start + _SEGMENTATION_BLOCK, self.num_frames))
        flags = None
        if _EXTERNAL_FLAG in self._component_ids:
            flags = self._reader.read(_EXTERNAL_FLAG, frames).astype(bool, copy=False)
        loaded: _SegmentationBlock = (
            self._reader.read(_CONTOURS, frames).astype(np.int32, copy=False),
            self._reader.read(_CONTOUR_COUNT, frames).astype(np.uint32, copy=False),
            self._reader.read(_CONTOUR_LENGTH, frames).astype(np.uint32, copy=False),
            flags,
        )
        self._segmentation_cache[block] = loaded
        if len(self._segmentation_cache) > _SEGMENTATION_CACHE_SIZE:
            self._segmentation_cache.popitem(last=False)
        return loaded

    def _require_segmentation(self) -> None:
        """Raise NotImplementedError when the file has no segmentation."""
        if not self._has_segmentation:
            raise NotImplementedError(f"{self._path.name} has no segmentation data")

    def segmentation_window(self, identity: int, start: int, stop: int) -> SegmentationWindow:
        """Return an identity's segmentation contours for frames ``[start, stop)``.

        Valid contours are packed first on each frame, as the file stores
        them. Windows are read from the file 300 frames at a time, across
        every slot, and the last few are kept.

        Args:
            identity: Identity index.
            start: First frame, inclusive.
            stop: Last frame, exclusive.

        Returns:
            The window; ``contours`` is ``(stop - start, C, P, 2)`` int32.

        Raises:
            NotImplementedError: If the file has no segmentation.
            ValueError: If the identity or frame range is out of bounds.
        """
        self._require_segmentation()
        self._check_identity(identity)
        if not 0 <= start <= stop <= self.num_frames:
            raise ValueError(f"frame range [{start}, {stop}) is not within [0, {self.num_frames})")
        if start == stop:
            contours, points = self._segmentation_capacity
            has_flags = _EXTERNAL_FLAG in self._component_ids
            return SegmentationWindow(
                contours=np.zeros((0, contours, points, 2), dtype=np.int32),
                contour_count=np.zeros(0, dtype=np.uint32),
                contour_length=np.zeros((0, contours), dtype=np.uint32),
                external_flag=np.zeros((0, contours), dtype=bool) if has_flags else None,
                start=start,
            )

        parts: list[_SegmentationBlock] = []
        for block in range(start // _SEGMENTATION_BLOCK, (stop - 1) // _SEGMENTATION_BLOCK + 1):
            offset = block * _SEGMENTATION_BLOCK
            rows = slice(
                max(start, offset) - offset, min(stop, offset + _SEGMENTATION_BLOCK) - offset
            )
            contours, count, length, flags = self._segmentation_block(block)
            parts.append(
                (
                    contours[rows, identity],
                    count[rows, identity],
                    length[rows, identity],
                    None if flags is None else flags[rows, identity],
                )
            )
        flag_parts = [p[3] for p in parts]
        return SegmentationWindow(
            contours=np.concatenate([p[0] for p in parts]),
            contour_count=np.concatenate([p[1] for p in parts]),
            contour_length=np.concatenate([p[2] for p in parts]),
            external_flag=None if flag_parts[0] is None else np.concatenate(flag_parts),
            start=start,
        )

    def iter_segmentation(self, identity: int, block: int = 300) -> Iterator[SegmentationWindow]:
        """Yield consecutive segmentation windows covering every frame.

        Arguments are validated on the call, not on the first ``next()``.

        Args:
            identity: Identity index.
            block: Frames per window; the last window may be shorter.

        Raises:
            NotImplementedError: If the file has no segmentation.
            ValueError: If ``block`` is not positive or the identity is out of range.
        """
        self._require_segmentation()
        self._check_identity(identity)
        if block <= 0:
            raise ValueError(f"block must be positive, got {block}")
        return self._segmentation_windows(identity, block)

    def _segmentation_windows(self, identity: int, block: int) -> Iterator[SegmentationWindow]:
        """Yield the windows of :meth:`iter_segmentation`."""
        for start in range(0, self.num_frames, block):
            yield self.segmentation_window(identity, start, min(start + block, self.num_frames))
