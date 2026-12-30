"""NWB adapter for PoseData using ndx-pose and ndx-jabs."""

from __future__ import annotations

import collections
import dataclasses
import datetime
import json
import logging
import re
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from jabs.core.pose_skeleton import KeypointIndex

try:
    from hdmf.backends.hdf5 import H5DataIO
    from ndx_jabs import ContourSeries, JaxAgingStudyMetaData, JaxAgingSubject, JaxStudySubject
    from ndx_pose import PoseEstimation, PoseEstimationSeries, Skeleton, Skeletons
    from pynwb import NWBHDF5IO, NWBFile, TimeSeries
    from pynwb.core import ScratchData
    from pynwb.file import Subject

    _NWB_AVAILABLE = True
except ImportError:
    _NWB_AVAILABLE = False

try:
    # Optional extension used only by the --multisubject write path. Kept in a
    # separate guard so a missing extension does not disable the default
    # per-identity (ndx-pose) path.
    from ndx_multisubjects import NdxMultiSubjectsNWBFile, SubjectsTable

    _MULTISUBJECTS_AVAILABLE = True
except ImportError:
    _MULTISUBJECTS_AVAILABLE = False

from jabs.core.enums import StorageFormat
from jabs.core.exceptions import MissingOptionalDependencyError
from jabs.core.types import DynamicObjectData, PoseData, SegmentationData
from jabs.io.base import Adapter
from jabs.io.registry import register_adapter

logger = logging.getLogger(__name__)

_JABS_NWB_FORMAT_VERSION = 1

# The pynwb Subject fields that are free text; a number is written as text.
SUBJECT_TEXT_FIELDS = ("subject_id", "genotype", "strain", "description")

# Subject fields stored by ndx-jabs' JaxStudySubject (generic JAX study identifiers) and
# JaxAgingSubject (aging study measurements, which extends JaxStudySubject). Numeric ones
# are coerced with float(); the rest are written as text.
_JAX_STUDY_TEXT_FIELDS = ("housing_id", "test_chamber")
_JAX_AGING_FLOAT_FIELDS = ("cfi", "cfi_norm", "pll")
_JAX_AGING_TEXT_FIELDS = ("diet",)
# Session-level aging study fields, stored by ndx-jabs' JaxAgingStudyMetaData.
_JAX_AGING_SESSION_TEXT_FIELDS = ("batch", "tester")

# Maps canonical keypoint name → its integer index in KeypointIndex.
# Used by _sort_body_parts to recover the correct keypoint order from
# PoseEstimationSeries names, since pynwb returns series alphabetically from HDF5.
_KEYPOINT_ORDER: dict[str, int] = {kpt.name: kpt.value for kpt in KeypointIndex}


def _sort_body_parts(names: list[str]) -> list[str]:
    """Return keypoint names sorted by canonical KeypointIndex order.

    Names present in KeypointIndex are sorted by their enum value.  Names not
    found in KeypointIndex are appended at the end, sorted alphabetically.

    Args:
        names: Keypoint names as returned by pynwb (alphabetical HDF5 order).

    Returns:
        Names reordered so that known keypoints follow KeypointIndex order,
        with any unrecognized names appended afterward.
    """
    known = [n for n in names if n in _KEYPOINT_ORDER]
    unknown = [n for n in names if n not in _KEYPOINT_ORDER]
    return sorted(known, key=lambda n: _KEYPOINT_ORDER[n]) + sorted(unknown)


_JABS_METADATA_KEY = "jabs_metadata"
_IDENTITY_MASK_KEY = "jabs_identity_mask"
_BOUNDING_BOXES_PREFIX = "jabs_bounding_boxes"
_PROCESSING_MODULE_NAME = "behavior"
_PROCESSING_MODULE_DESC = "JABS pose estimation data"
_SKELETON_NAME = "subject"
_CONTOUR_SERIES_PREFIX = "jabs_segmentation_contours"
# Padding value for unused contour vertices and unused contour slots, matching what
# JABS pose files use.
_SEG_PADDING = -1
_REFERENCE_FRAME = "Top-left corner of video frame, x increases rightward, y increases downward"
_CONFIDENCE_DEFINITION = "0.0=invalid/missing keypoint, >0.0=valid keypoint"
_DYNAMIC_CONFIDENCE_DEFINITION = (
    "1.0=valid object instance in this slot, 0.0=slot unoccupied at this prediction"
)


def _contour_series_key(identity_name: str) -> str:
    """Return the data interface name for the segmentation contours of a given identity."""
    return f"{_CONTOUR_SERIES_PREFIX}_{identity_name}"


def _check_container_names(identity_names: Sequence[str], data: PoseData) -> None:
    """Raise if two things written to the behavior module would share a name.

    Identity containers, the identity mask, the per-identity bounding box and contour
    series, and the object containers all live in one namespace. The derived names embed
    the identity name, so an identity named ``jabs_segmentation_contours_mouse`` collides
    with the contour series of the identity ``mouse``, and one named ``jabs_identity_mask``
    collides with the mask. Only names that actually clash are rejected.

    Args:
        identity_names: Sanitized names of the identities written to this file.
        data: The PoseData being written.

    Raises:
        ValueError: If any name would be used more than once in the behavior module.
    """
    names: list[str] = [
        "Skeletons",
        _IDENTITY_MASK_KEY,
        *identity_names,
        *(name for name, pts in data.static_objects.items() if pts.ndim == 2),
        *data.dynamic_objects,
    ]
    if data.bounding_boxes is not None:
        names.extend(_bounding_box_key(name) for name in identity_names)
    if data.segmentation_data is not None:
        names.extend(_contour_series_key(name) for name in identity_names)
    duplicates = sorted(n for n, count in collections.Counter(names).items() if count > 1)
    if duplicates:
        raise ValueError(
            f"These names would be used more than once in the NWB behavior module: "
            f"{duplicates}. An identity or object name collides with a name JABS generates "
            f"(for example '{_IDENTITY_MASK_KEY}' or "
            f"'{_CONTOUR_SERIES_PREFIX}_<identity>'); rename it."
        )


def _bounding_box_key(identity_name: str) -> str:
    """Return the TimeSeries name for bounding boxes of a given identity."""
    return f"{_BOUNDING_BOXES_PREFIX}_{identity_name}"


def _bounding_box_description(identity_name: str) -> str:
    """Return the TimeSeries description for bounding boxes of a given identity.

    The description does not promise a single missing-value sentinel, because the
    writer cannot guarantee one. Missing boxes are usually NaN - the legacy v8
    reader initialized its regrouped array with NaN and filled only the slots
    id_mask marks valid - but ``jabs-cli convert-parquet`` before 0.55 rewrote every
    NaN coordinate to -1, including rows it marked valid in id_mask, and an
    integer-typed ``poseest/bbox`` dataset cannot hold NaN at all (the NaN fill casts
    to 0). Normalizing the value here would change the exported coordinates and break
    the lossless roundtrip, so the ambiguity is documented instead.
    """
    return (
        f"Per-frame bounding box for identity '{identity_name}': "
        "[[upper_left_x, upper_left_y], [lower_right_x, lower_right_y]]; frames without a "
        "box carry a source-dependent fill value (NaN for float pose data, or a sentinel "
        "such as -1 or 0 from some converters) rather than one guaranteed sentinel, so "
        "treat non-finite or negative coordinates as absent"
    )


def _stack_identity_datasets(
    datasets: Sequence[Any], dtype: npt.DTypeLike | None = None
) -> npt.NDArray[Any]:
    """Stack one per-identity dataset into a single identity-first array.

    ``np.stack`` on a list comprehension would hold every identity's array and the
    combined array at the same time, which doubles the peak for the contour dataset -
    the largest thing in the file. Filling a preallocated array one identity at a time
    keeps only a single identity's slice alive alongside the result.

    Args:
        datasets: One per identity, all the same shape, in identity order. Each must
            support ``[:]``, which covers both an h5py dataset and an ndarray.
        dtype: dtype for the result. Defaults to the first dataset's own dtype, and each
            identity is converted as it is assigned rather than in a second pass.

    Returns:
        An array of shape (len(datasets), *dataset_shape).
    """
    first = np.asarray(datasets[0][:])
    if len(datasets) == 1:
        # Per-identity files hold exactly one identity: add the axis as a view rather than
        # allocating a second array as large as the one just read.
        return first[np.newaxis] if dtype is None else first.astype(dtype, copy=False)[np.newaxis]
    stacked = np.empty(
        (len(datasets), *first.shape), dtype=first.dtype if dtype is None else dtype
    )
    stacked[0] = first
    del first
    for i, dataset in enumerate(datasets[1:], start=1):
        stacked[i] = dataset[:]
    return stacked


class _SegmentationMerger:
    """Assembles per-identity segmentation into one array, one identity at a time.

    Contours can be gigabytes, so collecting every identity's array and then concatenating
    them would peak at twice the final size. This writes each identity straight into a
    destination allocated once, letting the caller release the identity's own array
    afterward, so the peak is the final array plus one identity.

    The producer sizes a pose file's contour array to the maxima it observed over that
    whole video (see ``contour_capacity``/``point_capacity`` in JABS-pose's
    ``video_pose.py``), so two files can legitimately pad to different numbers of contour
    slots and vertices. The destination is sized from the first identity added and grown
    (a one-off copy) if a later identity needs more, rather than assuming they line up.
    ``vertex_counts`` stays authoritative, so slots added by padding read as unused.

    Attributes:
        complete: False once an identity without segmentation has been added.
    """

    def __init__(self, num_identities: int) -> None:
        """Initialize an empty merger.

        Args:
            num_identities: Number of identities in the merged result.
        """
        self._num_identities = num_identities
        self._contours: npt.NDArray[np.signedinteger[Any]] | None = None
        self._vertex_counts: npt.NDArray[np.uint32] | None = None
        self._is_external: npt.NDArray[np.bool_] | None = None
        self._filled: set[int] = set()
        self.complete = True

    def add(self, slot: int, part: SegmentationData | None) -> None:
        """Copy one identity's segmentation into its slot of the merged result.

        Args:
            slot: Position of the identity along the merged identity axis.
            part: The identity's segmentation, with a leading identity axis of length 1,
                or None if that identity has none. Segmentation is all-or-nothing in
                PoseData, so one missing part discards the whole result.

        Raises:
            ValueError: If the slot is out of range or already filled, if the part does not
                hold exactly one identity, or if its frame count differs from the
                identities already added.
        """
        if not 0 <= slot < self._num_identities:
            raise ValueError(f"identity slot {slot} is outside 0..{self._num_identities - 1}")
        if slot in self._filled:
            raise ValueError(f"duplicate identity slot {slot}")
        self._filled.add(slot)
        if part is None:
            self.complete = False
            self._contours = self._vertex_counts = self._is_external = None
            return
        if not self.complete:
            return
        if part.contours.shape[0] != 1:
            raise ValueError(
                f"expected one identity per file, got {part.contours.shape[0]} in segmentation"
            )

        _, n_frames, n_contours, n_vertices, _ = part.contours.shape
        self._reserve(n_frames, n_contours, n_vertices, part.contours.dtype)
        assert self._contours is not None
        assert self._vertex_counts is not None
        assert self._is_external is not None
        self._contours[slot, :, :n_contours, :n_vertices] = part.contours[0]
        self._vertex_counts[slot, :, :n_contours] = part.vertex_counts[0]
        self._is_external[slot, :, :n_contours] = part.is_external[0]

    def _reserve(
        self, n_frames: int, n_contours: int, n_vertices: int, dtype: np.dtype[Any]
    ) -> None:
        """Make the destination large enough for an identity of the given shape."""
        if self._contours is None:
            self._contours = np.full(
                (self._num_identities, n_frames, n_contours, n_vertices, 2),
                _SEG_PADDING,
                dtype=dtype,
            )
            self._vertex_counts = np.zeros(
                (self._num_identities, n_frames, n_contours), dtype=np.uint32
            )
            self._is_external = np.zeros(
                (self._num_identities, n_frames, n_contours), dtype=np.bool_
            )
            return

        assert self._vertex_counts is not None
        assert self._is_external is not None
        _, cur_frames, cur_contours, cur_vertices, _ = self._contours.shape
        if n_frames != cur_frames:
            raise ValueError(
                f"segmentation frame count mismatch between identity files: "
                f"{n_frames} vs {cur_frames}"
            )
        new_dtype = np.promote_types(self._contours.dtype, dtype)
        new_contours = max(cur_contours, n_contours)
        new_vertices = max(cur_vertices, n_vertices)
        if (new_contours, new_vertices, new_dtype) == (
            cur_contours,
            cur_vertices,
            self._contours.dtype,
        ):
            return

        grown = np.full(
            (self._num_identities, cur_frames, new_contours, new_vertices, 2),
            _SEG_PADDING,
            dtype=new_dtype,
        )
        grown[:, :, :cur_contours, :cur_vertices] = self._contours
        counts = np.zeros((self._num_identities, cur_frames, new_contours), dtype=np.uint32)
        counts[:, :, :cur_contours] = self._vertex_counts
        external = np.zeros((self._num_identities, cur_frames, new_contours), dtype=np.bool_)
        external[:, :, :cur_contours] = self._is_external
        self._contours, self._vertex_counts, self._is_external = grown, counts, external

    def result(self) -> SegmentationData | None:
        """Return the merged segmentation.

        Returns:
            The combined SegmentationData, or None if no identity was added or any
            identity had none.
        """
        if not self.complete or self._contours is None:
            return None
        assert self._vertex_counts is not None
        assert self._is_external is not None
        return SegmentationData(
            contours=self._contours,
            vertex_counts=self._vertex_counts,
            is_external=self._is_external,
        )


def _merge_segmentation(parts: list[SegmentationData | None]) -> SegmentationData | None:
    """Concatenate per-identity segmentation along the identity axis.

    Args:
        parts: One SegmentationData per identity file, in identity order.

    Returns:
        The combined SegmentationData, or None if any part is missing. Segmentation is
        all-or-nothing in PoseData, so a partial set cannot be represented.
    """
    merger = _SegmentationMerger(len(parts))
    for slot, part in enumerate(parts):
        merger.add(slot, part)
    return merger.result()


@register_adapter(StorageFormat.NWB, PoseData, priority=10)
class PoseNWBAdapter(Adapter):
    """NWB adapter for PoseData."""

    def __init__(self) -> None:
        """Initialize the adapter, raising ImportError if NWB deps are not installed."""
        self._require_nwb()

    @staticmethod
    def _require_nwb() -> None:
        """Raise a clear ImportError if pynwb / ndx-pose / ndx-jabs are not installed."""
        if not _NWB_AVAILABLE:
            raise MissingOptionalDependencyError(
                "pynwb, ndx-pose and ndx-jabs are required for NWB format support. "
                "Install with: pip install 'jabs-io[nwb]'",
                extra="nwb",
            )

    @staticmethod
    def _require_multisubjects() -> None:
        """Raise a clear ImportError if the ndx-multisubjects extension is missing."""
        if not _MULTISUBJECTS_AVAILABLE:
            raise MissingOptionalDependencyError(
                "The ndx-multisubjects extension is required for multisubject NWB "
                "output. Install with: pip install 'jabs-io[nwb]'",
                extra="nwb",
            )

    @classmethod
    def can_handle(cls, data_type):  # noqa: D102
        return data_type is PoseData

    def write(self, data: PoseData, path: str | Path, **kwargs) -> None:
        """Write PoseData to NWB file(s).

        By default, one NWB file is written per identity.  ``path`` is used as a
        naming template — the base file is *not* created; instead, each identity
        is written to a sibling file whose stem is ``{path.stem}_{identity_name}``.
        Identity names come from ``data.external_ids`` (sanitized for HDF5
        compatibility) or fall back to ``subject_1``, ``subject_2``, … when
        ``external_ids`` is ``None``.

        Pass ``multisubject=True`` to instead write a single, self-contained file
        at ``path`` containing every identity, using the ``ndx-multisubjects``
        extension (an :class:`NdxMultiSubjectsNWBFile` with a ``SubjectsTable``
        listing all subjects).  This mode is intended for sharing/DANDI.

        Example — per-identity files (default) with external IDs::

            save(pose_data, "session.nwb")
            # pose_data.external_ids = ["mouse_a", "mouse_b"]
            # → session_mouse_a.nwb
            # → session_mouse_b.nwb

        Example — per-identity files without external IDs::

            save(pose_data, "session.nwb")
            # pose_data.external_ids = None
            # → session_subject_1.nwb
            # → session_subject_2.nwb

        Example — single multisubject file::

            save(pose_data, "session.nwb", multisubject=True)
            # → session.nwb  (all identities + SubjectsTable)

        The NWB layout written by this adapter (ndx-pose 0.2, ndx-jabs 0.1)::

            acquisition/
              SubjectsTable           ← multisubject mode only: one row per subject
            processing/behavior/
              Skeletons/
                subject/              ← animal skeleton (keypoints + edges)
                <obj_name>/           ← one Skeleton per static object
              <identity_name>/        ← one PoseEstimation per identity
                <keypoint>/           ← one PoseEstimationSeries per keypoint
              <obj_name>/             ← one PoseEstimation per static object
                <obj_name>_0/         ← one PoseEstimationSeries per point
              jabs_identity_mask              ← TimeSeries, uint8 presence mask
              jabs_bounding_boxes_<identity>  ← TimeSeries per identity, optional (num_frames, 2, 2)
              jabs_segmentation_contours_<identity>  ← ndx-jabs ContourSeries per identity, optional
            scratch/
              jabs_metadata           ← JSON: format_version, cm_per_pixel,
                                        identity_names, metadata, …

        Args:
            data: The PoseData to write.
            path: Output file path (.nwb).  In the default per-identity mode this
                is a naming template; the actual files are written alongside it.
                In multisubject mode the single file is written at this path.
            **kwargs:
                multisubject (bool): Write a single multi-subject file using the
                    ndx-multisubjects extension instead of one file per identity.
                    Default ``False``.
                session_description (str): NWB session description string.
                    Default ``"JABS PoseEstimation Data"``.
                session_start_time (datetime.datetime): NWB session start time.
                    Default: current UTC time at write time.
                identifier (str): NWB file identifier.  Default: random UUID.
                skeleton_name (str): Name for the animal Skeleton object.
                    Default ``"subject"``.

        Raises:
            ValueError: If sanitized identity names are not unique (collision
                after special-character replacement).
            ImportError: If ``multisubject=True`` but the ndx-multisubjects
                extension is not installed.
        """
        path = Path(path)
        multisubject = kwargs.get("multisubject", False)

        if multisubject:
            self._write_multisubject(data, path, **kwargs)
        else:
            self._write_per_identity(data, path, **kwargs)

    def read(self, path: str | Path, data_type: type | None = None) -> PoseData:
        """Read PoseData from an NWB file.

        Handles both multisubject and per-identity file layouts transparently —
        no kwargs are needed; the file records which layout was used in its
        embedded ``jabs_metadata``.

        **Multisubject layout:** point ``path`` at a file written with
        ``multisubject=True``.  All identities are returned in one ``PoseData``.

        **Per-identity layout:** point ``path`` at *any one* of the sibling
        files.  The reader detects the per-identity flag in the embedded
        ``jabs_metadata``, then globs for siblings matching
        ``{base_stem}_*.nwb`` in the same directory, filters to those that
        belong to the same write session (matching ``split_subject_count``), sorts
        by ``source_identity_index``, and concatenates them into a single
        ``PoseData`` with all identities restored in their original order.

        The legacy combined single-file layout (a plain ``NWBFile`` with multiple
        identities, written by JABS versions before this change) is no longer
        supported and raises ``ValueError``.

        Example::

            # Multisubject single file
            pose_data = load("session.nwb", PoseData)

            # Per-identity — point at any sibling; result is the same
            pose_data = load("session_mouse_a.nwb", PoseData)
            pose_data = load("session_mouse_b.nwb", PoseData)

        Args:
            path: Path to an NWB file written by this adapter.
            data_type: Ignored; present for interface compatibility.

        Returns:
            ``PoseData`` with all identities merged in their original order.

        Raises:
            ValueError: If no ``PoseEstimation`` containers are found, if the
                expected number of sibling files cannot be located when reading a
                per-identity layout, or if the file uses the unsupported legacy
                single-file layout.
        """
        path = Path(path)
        pose_data, jabs_meta = self._read_single(path)

        if jabs_meta.get("multisubject", False):
            return pose_data

        if jabs_meta.get("per_identity_files", False):
            # Move this file's contours into the merger and drop them from pose_data, so
            # the only live copy is the merger's and no reference outlives this call.
            segmentation = _SegmentationMerger(jabs_meta["split_subject_count"])
            segmentation.add(
                jabs_meta.get("source_identity_index", 0), pose_data.segmentation_data
            )
            pose_data = dataclasses.replace(pose_data, segmentation_data=None)
            return self._read_merged(path, jabs_meta, pose_data, segmentation)

        raise ValueError(
            f"{path} uses the legacy combined single-file NWB layout, which is no "
            "longer supported. Re-export with a current version of JABS "
            "(per-identity files, or multisubject mode)."
        )

    # ------------------------------------------------------------------
    # Write helpers
    # ------------------------------------------------------------------

    def _write_multisubject(self, data: PoseData, path: Path, **kwargs) -> None:
        """Write all identities to a single self-contained multisubject NWB file.

        Builds an :class:`NdxMultiSubjectsNWBFile` whose ``behavior`` processing
        module holds one ``PoseEstimation`` per identity (identical layout to the
        per-identity files), plus a ``SubjectsTable`` in ``acquisition`` listing
        every subject.  JABS round-trip fidelity rides on the ``jabs_metadata``
        scratch JSON; the ``SubjectsTable`` is for external (e.g. DANDI) consumers.

        Args:
            data: The PoseData to write.
            path: Output file path for the single combined .nwb file.
            **kwargs: Forwarded to :meth:`_make_nwb_file` (session metadata, etc.).
                Includes ``multisubject=True`` so an NdxMultiSubjectsNWBFile is built.

        Raises:
            ImportError: If the ndx-multisubjects extension is not installed.
            ValueError: If sanitized identity names are not unique.
        """
        self._require_multisubjects()
        num_identities = data.points.shape[0]
        identity_names = [self._identity_name(data, i) for i in range(num_identities)]
        if len(set(identity_names)) != len(identity_names):
            raise ValueError(f"Identity names are not unique after sanitization: {identity_names}")
        _check_container_names(identity_names, data)

        nwbfile = self._make_nwb_file(**kwargs)
        nwbfile.add_acquisition(self._build_subjects_table(data, identity_names))
        skeleton = self._make_skeleton(data.body_parts, data.edges, **kwargs)
        static_skeletons = self._build_static_skeletons(data.static_objects)
        dynamic_skeletons = self._build_dynamic_skeletons(data.dynamic_objects)
        skeletons = Skeletons(
            skeletons=[skeleton, *static_skeletons.values(), *dynamic_skeletons.values()]
        )

        behavior = nwbfile.create_processing_module(  # type: ignore[attr-defined]
            name=_PROCESSING_MODULE_NAME,
            description=_PROCESSING_MODULE_DESC,
        )
        behavior.add(skeletons)

        for i, name in enumerate(identity_names):
            pe = self._build_pose_estimation(
                name=name,
                points=data.points[i],
                point_mask=data.point_mask[i],
                body_parts=data.body_parts,
                fps=data.fps,
                skeleton=skeleton,
            )
            behavior.add(pe)
            if data.segmentation_data is not None:
                behavior.add(self._build_contour_series(name, data.segmentation_data, i, data.fps))

        for obj_name, obj_skeleton in static_skeletons.items():
            behavior.add(
                self._build_static_object_pose_estimation(
                    obj_name,
                    data.static_objects[obj_name],
                    obj_skeleton,
                    fps=data.fps,
                    num_frames=data.points.shape[1],
                )
            )

        for obj_name, obj_skeleton in dynamic_skeletons.items():
            behavior.add(
                self._build_dynamic_object_pose_estimation(
                    obj_name, data.dynamic_objects[obj_name], data.fps, obj_skeleton
                )
            )

        behavior.add(
            TimeSeries(
                name=_IDENTITY_MASK_KEY,
                data=data.identity_mask.T.astype(np.uint8),  # (num_frames, num_identities)
                unit="bool",
                description=(
                    "Per-frame identity presence mask, one column per identity "
                    "(in the order of identity_names in jabs_metadata); "
                    "1=identity present in frame, 0=absent"
                ),
                rate=float(data.fps),
            )
        )

        if data.bounding_boxes is not None:
            for i, name in enumerate(identity_names):
                behavior.add(
                    TimeSeries(
                        name=_bounding_box_key(name),
                        data=data.bounding_boxes[i],  # (num_frames, 2, 2)
                        unit="pixels",
                        description=_bounding_box_description(name),
                        rate=float(data.fps),
                    )
                )

        jabs_meta = self._build_jabs_metadata(data, identity_names, multisubject=True)
        nwbfile.add_scratch(
            ScratchData(
                name=_JABS_METADATA_KEY,
                data=json.dumps(jabs_meta, default=_json_default),
                description="JABS-specific metadata for lossless PoseData roundtrip",
            )
        )

        with NWBHDF5IO(str(path), mode="w") as io:
            io.write(nwbfile)

    def _write_per_identity(self, data: PoseData, path: Path, **kwargs) -> None:
        num_identities = data.points.shape[0]
        all_names = [self._identity_name(data, i) for i in range(num_identities)]
        # Shared by every file of this write, so a reader can tell them from stale files
        # left at the same stem by an earlier export.
        write_set_id = uuid.uuid4().hex
        if len(set(all_names)) != len(all_names):
            raise ValueError(f"Identity names are not unique after sanitization: {all_names}")
        # Check every file before writing the first, so a bad name cannot leave a
        # partial set of per-identity files behind.
        for name in all_names:
            _check_container_names([name], data)

        for i in range(num_identities):
            identity_name = self._identity_name(data, i)
            identity_path = self._identity_file_path(path, identity_name)

            raw_key, raw_meta = self._resolve_subject(data, i, identity_name)
            supplied_id = raw_meta.get("subject_id")
            subject_meta = {
                **raw_meta,
                "subject_id": raw_key if subject_value_is_absent(supplied_id) else supplied_id,
            }
            nwbfile = self._make_nwb_file(subject=self._make_subject(subject_meta), **kwargs)
            skeleton = self._make_skeleton(data.body_parts, data.edges, **kwargs)
            # Rebuild static/dynamic skeletons each iteration: HDMF objects can
            # only belong to one container, so they cannot be shared across files.
            static_skeletons = self._build_static_skeletons(data.static_objects)
            dynamic_skeletons = self._build_dynamic_skeletons(data.dynamic_objects)
            skeletons = Skeletons(
                skeletons=[skeleton, *static_skeletons.values(), *dynamic_skeletons.values()]
            )

            behavior = nwbfile.create_processing_module(  # type: ignore[attr-defined]
                name=_PROCESSING_MODULE_NAME,
                description=_PROCESSING_MODULE_DESC,
            )
            behavior.add(skeletons)

            pe = self._build_pose_estimation(
                name=identity_name,
                points=data.points[i],
                point_mask=data.point_mask[i],
                body_parts=data.body_parts,
                fps=data.fps,
                skeleton=skeleton,
            )
            behavior.add(pe)
            if data.segmentation_data is not None:
                behavior.add(
                    self._build_contour_series(identity_name, data.segmentation_data, i, data.fps)
                )

            for obj_name, obj_skeleton in static_skeletons.items():
                behavior.add(
                    self._build_static_object_pose_estimation(
                        obj_name,
                        data.static_objects[obj_name],
                        obj_skeleton,
                        fps=data.fps,
                        num_frames=data.points.shape[1],
                    )
                )

            for obj_name, obj_skeleton in dynamic_skeletons.items():
                behavior.add(
                    self._build_dynamic_object_pose_estimation(
                        obj_name, data.dynamic_objects[obj_name], data.fps, obj_skeleton
                    )
                )

            behavior.add(
                TimeSeries(
                    name=_IDENTITY_MASK_KEY,
                    data=data.identity_mask[i].astype(np.uint8),
                    unit="bool",
                    description=(
                        f"Per-frame presence mask for identity '{identity_name}'; "
                        "1=present in frame, 0=absent"
                    ),
                    rate=float(data.fps),
                )
            )

            if data.bounding_boxes is not None:
                behavior.add(
                    TimeSeries(
                        name=_bounding_box_key(identity_name),
                        data=data.bounding_boxes[i],  # (num_frames, 2, 2)
                        unit="pixels",
                        description=_bounding_box_description(identity_name),
                        rate=float(data.fps),
                    )
                )

            jabs_meta = self._build_jabs_metadata(
                data,
                [identity_name],
                per_identity_files=True,
                source_identity_index=i,
                split_subject_count=num_identities,
                write_set_id=write_set_id,
            )
            nwbfile.add_scratch(
                ScratchData(
                    name=_JABS_METADATA_KEY,
                    data=json.dumps(jabs_meta, default=_json_default),
                    description="JABS-specific metadata for lossless PoseData roundtrip",
                )
            )

            with NWBHDF5IO(str(identity_path), mode="w") as io:
                io.write(nwbfile)

    # ------------------------------------------------------------------
    # Read helpers
    # ------------------------------------------------------------------

    def _read_single(self, path: Path) -> tuple[PoseData, dict]:
        """Read a single NWB file and return (PoseData, jabs_metadata_dict).

        ``load_namespaces=True`` lets pynwb reconstruct the
        :class:`NdxMultiSubjectsNWBFile` subclass written in multisubject mode;
        it is a no-op for plain ndx-pose per-identity files.
        """
        with NWBHDF5IO(str(path), mode="r", load_namespaces=True) as io:
            nwbfile = io.read()
            behavior = nwbfile.processing[_PROCESSING_MODULE_NAME]

            # Parse JABS metadata
            jabs_meta_raw = str(nwbfile.scratch[_JABS_METADATA_KEY].data)
            jabs_meta = json.loads(jabs_meta_raw)

            # Discover PoseEstimation containers (skip Skeletons, TimeSeries)
            identity_names = jabs_meta.get("identity_names", [])
            identity_names_set = set(identity_names)
            dynamic_object_names = jabs_meta.get("dynamic_object_names", [])
            dynamic_object_shapes = jabs_meta.get("dynamic_object_shapes", {})
            pe_containers = {
                name: obj
                for name, obj in behavior.data_interfaces.items()
                if isinstance(obj, PoseEstimation)
            }

            if not pe_containers:
                raise ValueError(
                    f"No PoseEstimation containers found in behavior module of {path}"
                )

            # Separate animal identity containers from static object containers
            identity_pe_containers = {
                name: obj for name, obj in pe_containers.items() if name in identity_names_set
            }

            # Order containers by identity_names if available.
            # Fall back to sorted keys if identity_names is absent or none of
            # its entries match the containers found in the file.
            ordered_names = [n for n in identity_names if n in identity_pe_containers]
            if not ordered_names:
                ordered_names = sorted(identity_pe_containers.keys())

            # Derive body_parts order from series names using KeypointIndex.
            # pynwb returns PoseEstimationSeries alphabetically from HDF5; _sort_body_parts
            # restores the canonical order.  Missing canonical keypoints are padded with NaN
            # so the returned array always has a consistent shape.
            first_pe = identity_pe_containers[ordered_names[0]]
            series_in_file = set(first_pe.pose_estimation_series.keys())

            # All identity containers must carry the same keypoint series — they share
            # a single Skeleton and are written from the same body_parts list.
            for _name in ordered_names[1:]:
                _other = set(identity_pe_containers[_name].pose_estimation_series.keys())
                if _other != series_in_file:
                    raise ValueError(
                        f"NWB file {path} has inconsistent keypoints across identities: "
                        f"'{ordered_names[0]}' has {sorted(series_in_file)}, "
                        f"'{_name}' has {sorted(_other)}."
                    )

            missing_keypoints = [n for n in _KEYPOINT_ORDER if n not in series_in_file]
            canonical_present = [n for n in _KEYPOINT_ORDER if n in series_in_file]
            if not canonical_present:
                raise ValueError(
                    f"NWB file {path} contains no recognised JABS keypoints. "
                    f"Series found: {sorted(series_in_file)}. "
                    f"Expected at least one of: {_KEYPOINT_ORDER}."
                )
            if missing_keypoints:
                logger.warning(
                    "NWB file %s is missing %d canonical keypoint(s): %s. "
                    "Missing keypoints will be padded with NaN.",
                    path,
                    len(missing_keypoints),
                    missing_keypoints,
                )
            body_parts = _sort_body_parts(list(series_in_file) + missing_keypoints)

            unknown_keypoints = [bp for bp in body_parts if bp not in _KEYPOINT_ORDER]
            if unknown_keypoints:
                logger.warning(
                    "NWB file %s contains %d unrecognized keypoint(s): %s.",
                    path,
                    len(unknown_keypoints),
                    unknown_keypoints,
                )

            num_keypoints = len(body_parts)

            # Use a keypoint that is present in the file to determine num_frames and fps.
            present_body_parts = [bp for bp in body_parts if bp in series_in_file]
            if not present_body_parts:
                raise ValueError(
                    f"NWB file {path} contains no readable PoseEstimationSeries; "
                    "cannot determine frame count or frame rate."
                )
            fps_value = first_pe.pose_estimation_series[present_body_parts[0]].rate

            # Recover skeleton edges
            skeleton_obj = first_pe.skeleton
            if skeleton_obj is not None and skeleton_obj.edges is not None:
                raw_edges = np.array(skeleton_obj.edges[:])
                edges = [tuple(row) for row in raw_edges.tolist()]
            else:
                edges = []

            all_points = []
            all_point_mask = []

            for pe_name in ordered_names:
                pe = identity_pe_containers[pe_name]
                identity_present = next(
                    (bp for bp in present_body_parts if bp in pe.pose_estimation_series),
                    None,
                )
                if identity_present is None:
                    raise ValueError(
                        f"NWB file {path}: identity '{pe_name}' has no readable "
                        "PoseEstimationSeries; cannot determine frame count."
                    )
                num_frames = len(pe.pose_estimation_series[identity_present].data)
                identity_points = np.full((num_frames, num_keypoints, 2), np.nan)
                identity_mask = np.zeros((num_frames, num_keypoints), dtype=bool)
                for j, bp in enumerate(body_parts):
                    if bp not in pe.pose_estimation_series:
                        continue  # already NaN / False
                    series = pe.pose_estimation_series[bp]
                    identity_points[:, j, :] = np.array(series.data[:])
                    identity_mask[:, j] = np.array(series.confidence[:]) > 0.0

                all_points.append(identity_points)
                all_point_mask.append(identity_mask)

            points = np.stack(all_points, axis=0)
            point_mask = np.stack(all_point_mask, axis=0)

            # Identity mask
            # Per-identity files store (num_frames,); single files store (num_frames, num_identities).
            # Both need to be returned as (num_identities, num_frames).
            identity_mask_ts = behavior[_IDENTITY_MASK_KEY]
            identity_mask = np.array(identity_mask_ts.data[:]).astype(bool)
            if identity_mask.ndim == 1:
                identity_mask = identity_mask[np.newaxis, :]  # (1, num_frames)
            else:
                identity_mask = identity_mask.T  # (num_identities, num_frames)

            # Bounding boxes — one TimeSeries per identity, each (num_frames, 2, 2).
            # Stack to (num_identities, num_frames, 2, 2). Present only if all identity
            # containers exist (bounding boxes are all-or-nothing in PoseData).
            bounding_boxes = None
            bb_keys = [_bounding_box_key(name) for name in ordered_names]
            if all(k in behavior.data_interfaces for k in bb_keys):
                bounding_boxes = np.stack(
                    [np.array(behavior[k].data[:]) for k in bb_keys], axis=0
                )  # (num_identities, num_frames, 2, 2)

            # Recover JABS-specific fields
            cm_per_pixel = jabs_meta.get("cm_per_pixel")
            # Per-identity files store the full external_ids and subjects dicts, but
            # this intermediate PoseData holds only one identity. Pass None here and
            # recover the full values from jabs_meta in _read_merged.
            per_id = jabs_meta.get("per_identity_files", False)
            external_ids = None if per_id else jabs_meta.get("external_ids")
            subjects = None if per_id else jabs_meta.get("subjects")
            metadata = jabs_meta.get("metadata", {})

            # Read dynamic objects from NWB-native PoseEstimation containers.
            dynamic_objects = self._read_dynamic_objects(
                pe_containers, dynamic_object_names, dynamic_object_shapes, int(fps_value)
            )

            # Read static objects from NWB-native PoseEstimation containers.
            static_object_names = jabs_meta.get("static_object_names", [])
            static_objects = self._read_static_objects(pe_containers, static_object_names)

            # Read segmentation contours from the behavior module, where one ContourSeries
            # per identity sits beside that identity's PoseEstimation. Files written before
            # this field existed have no 'has_segmentation' key, and none of them carry
            # contours either.
            segmentation_data = None
            if jabs_meta.get("has_segmentation", False):
                segmentation_data = self._read_contour_series(behavior, ordered_names)
                if segmentation_data is None:
                    logger.warning(
                        "NWB file %s claims segmentation but one or more identities have no "
                        "ContourSeries; reading without it",
                        path,
                    )

        pose_data = PoseData(
            points=points,
            point_mask=point_mask,
            identity_mask=identity_mask,
            body_parts=body_parts,
            edges=edges,
            fps=int(fps_value),
            cm_per_pixel=cm_per_pixel,
            bounding_boxes=bounding_boxes,
            segmentation_data=segmentation_data,
            static_objects=static_objects,
            dynamic_objects=dynamic_objects,
            external_ids=external_ids,
            subjects=subjects,
            metadata=metadata,
        )
        return pose_data, jabs_meta

    @staticmethod
    def _is_sibling(meta: dict, total: int, write_set_id: str | None) -> bool:
        """Return whether a file's metadata says it belongs to the given per-identity set."""
        return bool(
            meta.get("per_identity_files")
            and meta.get("split_subject_count") == total
            and meta.get("write_set_id") == write_set_id
        )

    @staticmethod
    def _read_jabs_metadata(path: Path) -> dict | None:
        """Read only the ``jabs_metadata`` of an NWB file, leaving its datasets unread.

        Args:
            path: NWB file to inspect.

        Returns:
            The decoded metadata, or None if the file is unreadable or has none, which is
            how a truncated or foreign file that merely matched a glob presents.
        """
        try:
            with NWBHDF5IO(str(path), mode="r", load_namespaces=True) as io:
                nwbfile = io.read()
                return json.loads(str(nwbfile.scratch[_JABS_METADATA_KEY].data))
        except (OSError, KeyError, ValueError) as exc:
            logger.warning("Ignoring %s: cannot read jabs_metadata (%s)", path, exc)
            return None

    def _read_merged(
        self,
        path: Path,
        jabs_meta: dict,
        first_read: PoseData,
        segmentation: _SegmentationMerger,
    ) -> PoseData:
        """Auto-detect and merge sibling per-identity NWB files.

        Args:
            path: The sibling file the caller opened.
            jabs_meta: That file's ``jabs_metadata``.
            first_read: The PoseData already read from ``path``, reused so the file is
                not read a second time. Its segmentation must already have been moved
                into ``segmentation`` and cleared.
            segmentation: Merger already holding ``path``'s segmentation; the siblings'
                are added to it as they are read.

        Returns:
            PoseData with all identities merged in their original order.
        """
        total = jabs_meta["split_subject_count"]
        stem = path.stem

        # Find the base stem by removing the identity suffix
        identity_name = jabs_meta["identity_names"][0]
        expected_suffix = f"_{identity_name}"
        base_stem = stem[: -len(expected_suffix)] if stem.endswith(expected_suffix) else stem

        # Glob for candidate siblings, then filter to only those whose
        # jabs_metadata identifies them as belonging to this specific file set
        # (same base_stem and split_subject_count). This prevents stale files from
        # prior runs matching the glob pattern and producing extra identities.
        #
        # Segmentation is the one large payload, so each sibling's is copied into the
        # merged array as soon as it is read and dropped from the sibling's PoseData,
        # instead of every sibling's being held until the end.
        # Files from before write_set_id existed carry none, and match on the count alone.
        write_set_id = jabs_meta.get("write_set_id")
        candidates = sorted(path.parent.glob(f"{base_stem}_*.nwb"))
        parts: list[tuple[int, PoseData, dict]] = []
        for sibling_path in candidates:
            if sibling_path == path:
                pd, meta = first_read, jabs_meta
            else:
                # Check the metadata alone first: a stale match must be skipped without
                # decompressing its contours, and without failing if it is unreadable.
                meta = self._read_jabs_metadata(sibling_path)
                if meta is None or not self._is_sibling(meta, total, write_set_id):
                    continue
                pd, _ = self._read_single(sibling_path)
                segmentation.add(meta.get("source_identity_index", 0), pd.segmentation_data)
                pd = dataclasses.replace(pd, segmentation_data=None)
            parts.append((meta.get("source_identity_index", 0), pd, meta))

        if len(parts) != total:
            raise ValueError(
                f"Expected {total} identity files for '{base_stem}', "
                f"found {len(parts)} matching candidates out of {len(candidates)} glob results"
            )

        parts.sort(key=lambda x: x[0])
        pose_datas = [pd for _, pd, _ in parts]

        # Validate consistency
        ref = pose_datas[0]
        for i, pd in enumerate(pose_datas[1:], 1):
            if pd.body_parts != ref.body_parts:
                raise ValueError(f"body_parts mismatch between file 0 and file {i}")
            if pd.fps != ref.fps:
                raise ValueError(f"fps mismatch between file 0 and file {i}")
            if pd.points.shape[1] != ref.points.shape[1]:
                raise ValueError(f"num_frames mismatch between file 0 and file {i}")

        # Merge arrays
        points = np.concatenate([pd.points for pd in pose_datas], axis=0)
        point_mask = np.concatenate([pd.point_mask for pd in pose_datas], axis=0)
        identity_mask = np.concatenate([pd.identity_mask for pd in pose_datas], axis=0)

        bounding_boxes = None
        if all(pd.bounding_boxes is not None for pd in pose_datas):
            bounding_boxes = np.concatenate([pd.bounding_boxes for pd in pose_datas], axis=0)

        segmentation_data = segmentation.result()

        # Recover external_ids and subjects from jabs_meta of the first file;
        # each per-identity file stores the full original values, so any file's meta will do.
        first_meta = parts[0][2]
        external_ids = first_meta.get("external_ids")
        subjects = first_meta.get("subjects")

        return PoseData(
            points=points,
            point_mask=point_mask,
            identity_mask=identity_mask,
            body_parts=ref.body_parts,
            edges=ref.edges,
            fps=ref.fps,
            cm_per_pixel=ref.cm_per_pixel,
            bounding_boxes=bounding_boxes,
            segmentation_data=segmentation_data,
            static_objects=ref.static_objects,
            dynamic_objects=ref.dynamic_objects,
            external_ids=external_ids,
            subjects=subjects,
            metadata=ref.metadata,
        )

    @staticmethod
    def _make_nwb_file(**kwargs) -> NWBFile:
        nwb_kwargs: dict = {
            "session_description": kwargs.get("session_description", "JABS PoseEstimation Data"),
            "session_start_time": kwargs.get(
                "session_start_time",
                datetime.datetime.now(datetime.UTC),
            ),
            "identifier": str(kwargs.get("identifier", uuid.uuid4())),
        }
        for _field in (
            "experimenter",
            "lab",
            "institution",
            "experiment_description",
            "session_id",
            "keywords",
        ):
            if kwargs.get(_field) is not None:
                nwb_kwargs[_field] = kwargs[_field]
        if kwargs.get("subject") is not None:
            nwb_kwargs["subject"] = kwargs["subject"]
        # NdxMultiSubjectsNWBFile is a drop-in NWBFile subclass (identical
        # constructor kwargs); only referenced when the extension is present.
        nwb_cls = NdxMultiSubjectsNWBFile if kwargs.get("multisubject") else NWBFile
        nwbfile = nwb_cls(**nwb_kwargs)
        aging_session = {
            name: str(kwargs[name])
            for name in _JAX_AGING_SESSION_TEXT_FIELDS
            if not subject_value_is_absent(kwargs.get(name))
        }
        if aging_session:
            nwbfile.add_lab_meta_data(JaxAgingStudyMetaData(**aging_session))
        return nwbfile

    @staticmethod
    def _make_subject(subject_meta: dict) -> Subject | JaxStudySubject | JaxAgingSubject:
        """Build a pynwb Subject from a subject metadata dict.

        DANDI requires ``species``, ``sex``, and either ``age`` or
        ``date_of_birth`` on every Subject.  ``age`` should be an ISO 8601
        duration string (e.g. ``"P70D"``).  ``date_of_birth`` should be an
        ISO 8601 datetime string (e.g. ``"2024-01-15T00:00:00+00:00"``); it
        is parsed to a timezone-aware :class:`datetime.datetime` before being
        passed to pynwb.

        Args:
            subject_meta: Dict with optional keys subject_id, sex, species,
                age, date_of_birth, genotype, strain, weight, description, plus the
                JAX study keys housing_id, test_chamber (text) and the aging study
                keys cfi, cfi_norm, pll (numeric) and diet (text).
                Absent values - ``None`` or a blank string, per
                :func:`subject_value_is_absent` - are omitted so pynwb uses its own
                defaults, rather than written through as an empty field that the
                DANDI validator then rejects.  ``date_of_birth`` accepts either an
                ISO 8601 string or a :class:`datetime.datetime`.

        When any aging study key is present the result is an ndx-jabs
        :class:`JaxAgingSubject`; otherwise when only housing_id or test_chamber is
        present it is a :class:`JaxStudySubject`; otherwise it is a plain Subject, so
        files without those keys do not depend on the extra types.

        Returns:
            A pynwb Subject (or JaxStudySubject / JaxAgingSubject) populated from the
            non-None fields.

        Raises:
            ValueError: If a numeric study-specific field is not a number.
        """
        _SUBJECT_FIELDS = (
            "subject_id",
            "sex",
            "species",
            "age",
            "genotype",
            "strain",
            "weight",
            "description",
        )
        kwargs: dict = {
            k: v
            for k, v in subject_meta.items()
            if k in _SUBJECT_FIELDS and not subject_value_is_absent(v)
        }
        # A number, such as a numeric mouse ID, is written as text, as in the SubjectsTable.
        for name in SUBJECT_TEXT_FIELDS:
            if name in kwargs:
                kwargs[name] = str(kwargs[name])
        dob_raw = subject_meta.get("date_of_birth")
        if not subject_value_is_absent(dob_raw):
            # Accept an already-parsed datetime as well as an ISO 8601 string, so a
            # programmatic caller passing a datetime is not punished for it.
            dob = (
                dob_raw
                if isinstance(dob_raw, datetime.datetime)
                else datetime.datetime.fromisoformat(dob_raw)
            )
            if dob.tzinfo is None:
                dob = dob.replace(tzinfo=datetime.UTC)
            kwargs["date_of_birth"] = dob

        study_kwargs: dict = {}
        for name in _JAX_STUDY_TEXT_FIELDS:
            value = subject_meta.get(name)
            if not subject_value_is_absent(value):
                study_kwargs[name] = str(value)

        aging_kwargs: dict = {}
        for name in _JAX_AGING_FLOAT_FIELDS:
            value = subject_meta.get(name)
            if subject_value_is_absent(value):
                continue
            try:
                aging_kwargs[name] = float(value)
            except (TypeError, ValueError) as err:
                raise ValueError(
                    f"subject field {name!r} must be a number, got {value!r}"
                ) from err
        for name in _JAX_AGING_TEXT_FIELDS:
            value = subject_meta.get(name)
            if not subject_value_is_absent(value):
                aging_kwargs[name] = str(value)

        if aging_kwargs:
            return JaxAgingSubject(**kwargs, **study_kwargs, **aging_kwargs)
        if study_kwargs:
            return JaxStudySubject(**kwargs, **study_kwargs)
        return Subject(**kwargs)

    @staticmethod
    def _resolve_subject(data: PoseData, index: int, identity_name: str) -> tuple[str, dict]:
        """Resolve the (default subject_id, metadata dict) for one identity.

        ``PoseData.subjects`` is keyed by the *raw* external IDs, while
        ``identity_name`` is the *sanitized* NWB container name.  Look metadata
        up by the raw external ID first, falling back to the sanitized name, so
        subject metadata survives identity names that required sanitization (e.g.
        ``"mouse/A"`` -> ``"mouse_A"``).  The returned default subject_id is the
        raw external ID when available, otherwise the sanitized name.

        Args:
            data: PoseData whose ``subjects``/``external_ids`` supply metadata.
            index: Identity index into ``data.external_ids``.
            identity_name: Sanitized NWB container name for this identity.

        Returns:
            A ``(default_subject_id, metadata)`` tuple.
        """
        subjects = data.subjects or {}
        raw_key = data.external_ids[index] if data.external_ids is not None else identity_name
        meta = subjects.get(raw_key)
        if meta is None:
            meta = subjects.get(identity_name, {})
        return raw_key, meta

    @staticmethod
    def _build_subjects_table(data: PoseData, identity_names: list[str]) -> SubjectsTable:
        """Build an ndx-multisubjects SubjectsTable with one row per identity.

        ``subject_id``, ``sex`` and ``species`` are required by the SubjectsTable
        spec and always written (defaulting to the raw external ID / sanitized
        name, ``"U"`` and ``""`` respectively when absent).  Optional columns are
        included only when at least one identity provides them, and every cell is
        coerced to ``str`` so each column is a homogeneous HDF5 text column — a
        DynamicTable requires every row to supply the same set of columns.

        Args:
            data: PoseData whose ``subjects`` dict supplies per-identity metadata.
            identity_names: Sanitized identity names, in order, one row each.

        Returns:
            A populated SubjectsTable ready to attach via ``add_acquisition``.
        """
        # Map JABS subject-dict keys -> optional SubjectsTable column names.
        optional_columns = {
            "age": "age",
            "date_of_birth": "date_of_birth",
            "description": "subject_description",
            "genotype": "genotype",
            "strain": "strain",
            "weight": "weight",
        }

        def _cell(value: object) -> str:
            return "" if value is None else str(value)

        # data.subjects is keyed by raw external IDs while identity_names are
        # sanitized; resolve each identity's (default subject_id, metadata) so
        # sanitized names (e.g. "mouse/A" -> "mouse_A") don't lose metadata.
        resolved = [
            PoseNWBAdapter._resolve_subject(data, i, name) for i, name in enumerate(identity_names)
        ]

        # An optional column is written for every row iff any identity provides it.
        present = {
            column
            for jabs_key, column in optional_columns.items()
            if any(jabs_key in meta for _, meta in resolved)
        }

        table = SubjectsTable(description="Subjects recorded in this session")
        for default_id, meta in resolved:
            row = {
                "subject_id": _cell(meta.get("subject_id")) or default_id,
                "sex": _cell(meta.get("sex")) or "U",
                "species": _cell(meta.get("species")),
            }
            for jabs_key, column in optional_columns.items():
                if column in present:
                    row[column] = _cell(meta.get(jabs_key))
            table.add_row(**row)
        return table

    @staticmethod
    def _make_skeleton(
        body_parts: list[str],
        edges: list[tuple[int, int]],
        **kwargs,
    ) -> Skeleton:  # type: ignore[valid-type]
        return Skeleton(
            name=kwargs.get("skeleton_name", _SKELETON_NAME),
            nodes=body_parts,
            edges=np.array(edges, dtype=np.uint8) if edges else None,
        )

    @staticmethod
    def _build_pose_estimation(
        name: str,
        points: np.ndarray,
        point_mask: np.ndarray,
        body_parts: list[str],
        fps: int,
        skeleton: Skeleton,  # type: ignore[valid-type]
    ) -> PoseEstimation:
        """Build a PoseEstimation container for one identity.

        Args:
            name: Name for this PoseEstimation (e.g., identity name).
            points: Shape (num_frames, num_keypoints, 2).
            point_mask: Shape (num_frames, num_keypoints).
            body_parts: List of body part names corresponding to keypoints.
            fps: Frames per second of the source video.
            skeleton: Skeleton object defining the keypoint connections.
        """
        series_list = []
        for j, bp_name in enumerate(body_parts):
            series = PoseEstimationSeries(
                name=bp_name,
                data=points[:, j, :],
                confidence=point_mask[:, j].astype(np.float64),
                confidence_definition=_CONFIDENCE_DEFINITION,
                description=f"(x, y) position of the {bp_name} keypoint for {name}",
                reference_frame=_REFERENCE_FRAME,
                rate=float(fps),
                unit="pixels",
            )
            series_list.append(series)

        return PoseEstimation(
            name=name,
            pose_estimation_series=series_list,
            description=f"Pose estimation for {name}",
            skeleton=skeleton,
            source_software="JABS",
        )

    @staticmethod
    def _build_contour_series(
        identity_name: str,
        seg: SegmentationData,
        index: int,
        fps: int,
    ) -> ContourSeries:  # type: ignore[valid-type]
        """Build a ContourSeries holding one identity's segmentation contours.

        The contour array is the largest dataset in the file by a wide margin and is
        mostly padding, so it is written chunked and gzipped. That typically costs
        a few percent of the raw size.

        Args:
            identity_name: Name of the identity these contours belong to.
            seg: Segmentation for every identity.
            index: Index of this identity in ``seg``.
            fps: Frames per second of the source video.

        Returns:
            A ContourSeries for this identity.
        """
        contours = seg.contours[index]  # (num_frames, num_contours, num_vertices, 2)

        # Chunk along the frame axis, targeting roughly 1 MiB per chunk so a reader
        # pulling a frame range does not have to decompress the whole video.
        bytes_per_frame = max(1, int(np.prod(contours.shape[1:])) * contours.dtype.itemsize)
        frames_per_chunk = max(1, min(contours.shape[0], (1 << 20) // bytes_per_frame))

        return ContourSeries(
            name=_contour_series_key(identity_name),
            data=H5DataIO(
                data=contours,
                chunks=(frames_per_chunk, *contours.shape[1:]),
                compression="gzip",
                compression_opts=4,
            ),
            vertex_count=seg.vertex_counts[index],
            is_external=seg.is_external[index],
            unit="pixels",
            reference_frame=_REFERENCE_FRAME,
            description=(
                f"Instance segmentation contours for identity '{identity_name}', as polygon "
                "outlines in (x, y) pixel coordinates. Only the first vertex_count vertices of "
                "each contour slot are real; the rest is padding. is_external marks an outer "
                "boundary True and a hole False."
            ),
            rate=float(fps),
        )

    @staticmethod
    def _read_contour_series(
        behavior: Any,
        ordered_names: list[str],
    ) -> SegmentationData | None:
        """Rebuild SegmentationData from the ContourSeries of each identity.

        Args:
            behavior: The ``behavior`` processing module holding one ContourSeries per
                identity, named by :func:`_contour_series_key`.
            ordered_names: Identity names in PoseData order.

        Returns:
            A SegmentationData covering every identity, or None when any identity is
            missing contours. Segmentation is all-or-nothing in PoseData, so a partial
            set cannot be represented and is treated as absent.

        Raises:
            ValueError: If the identities disagree on the contour array shape, which
                would mean the files were not written together.
        """
        series = []
        for name in ordered_names:
            key = _contour_series_key(name)
            if key not in behavior.data_interfaces:
                return None
            series.append(behavior[key])

        shapes = {tuple(s.data.shape) for s in series}
        if len(shapes) != 1:
            raise ValueError(
                f"Identities disagree on segmentation contour shape: {sorted(shapes)}"
            )

        # Keep the contour dtype the file was written with rather than converting: the
        # writer stores the pose file's own integer width, and a conversion here would
        # copy the largest array in the file for nothing.
        return SegmentationData(
            contours=_stack_identity_datasets([s.data for s in series]),
            vertex_counts=_stack_identity_datasets(
                [s.vertex_count for s in series], dtype=np.uint32
            ),
            is_external=_stack_identity_datasets([s.is_external for s in series], dtype=bool),
        )

    @staticmethod
    def _build_static_skeletons(
        static_objects: dict[str, npt.NDArray],
    ) -> dict[str, Skeleton]:  # type: ignore[valid-type]
        """Build a Skeleton for each 2-D static object array.

        Only arrays with ``ndim == 2`` (shape ``(N, 2)``) are supported.
        Objects with other shapes are skipped with a warning.

        Args:
            static_objects: Mapping of object name to coordinate array.

        Returns:
            Ordered dict mapping object name to its Skeleton.
        """
        skeletons: dict[str, Skeleton] = {}  # type: ignore[valid-type]
        for name, pts in static_objects.items():
            if pts.ndim != 2:
                logger.warning(
                    "Skipping static object %r: expected 2-D array (N, 2), got shape %s",
                    name,
                    pts.shape,
                )
                continue
            nodes = [f"{name}_{i}" for i in range(pts.shape[0])]
            skeletons[name] = Skeleton(name=name, nodes=nodes)
        return skeletons

    @staticmethod
    def _build_static_object_pose_estimation(
        name: str,
        points: npt.NDArray,
        skeleton: Skeleton,  # type: ignore[valid-type]
        fps: float,
        num_frames: int,
    ) -> PoseEstimation:
        """Build a PoseEstimation for a static (unchanging) spatial object.

        Each node in the skeleton corresponds to one row of ``points`` and is
        stored as a ``PoseEstimationSeries`` holding that same (x, y) value at
        two timestamps spanning the session (the first and last frame) rather
        than a single timestamp at t=0. A lone-timestamp series has shape (1, 2) —
        its non-time axis (2) is longer than its time axis (1), which
        nwbinspector's data-orientation check always flags regardless of the
        data being genuinely static. Repeating the constant value at both ends
        of the session keeps the value unchanged while satisfying that check.

        Args:
            name: Name for this PoseEstimation (matches the static object key).
            points: Shape (N, 2) array of x, y coordinates.
            skeleton: Skeleton with N nodes, one per point.
            fps: Frames per second of the source video, used to compute the
                last frame's timestamp.
            num_frames: Total number of frames in the session, used to compute
                the last frame's timestamp.

        Returns:
            PoseEstimation holding one two-timestamp series per point in ``points``.

        Raises:
            ValueError: If ``fps`` or ``num_frames`` is not positive.
        """
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        if num_frames <= 0:
            raise ValueError(f"num_frames must be positive, got {num_frames}")
        # The last frame is at (num_frames - 1) / fps, matching the rate-based timing of
        # every other series. Clamp to one frame period so a single-frame session still
        # yields two strictly ascending timestamps.
        end_time = max(num_frames - 1, 1) / fps
        timestamps = [0.0, end_time]
        series_list = [
            PoseEstimationSeries(
                name=f"{name}_{i}",
                data=np.tile(points[i].astype(np.float64), (2, 1)),  # shape (2, 2)
                confidence=np.ones(2, dtype=np.float64),
                confidence_definition="Static landmark; confidence is always 1.0",
                description=f"Static landmark '{name}' point {i}; constant for the session",
                timestamps=timestamps,
                unit="pixels",
                reference_frame=_REFERENCE_FRAME,
            )
            for i in range(points.shape[0])
        ]
        return PoseEstimation(
            name=name,
            pose_estimation_series=series_list,
            description=f"Static object: {name}",
            skeleton=skeleton,
            source_software="JABS",
        )

    @staticmethod
    def _build_dynamic_skeletons(
        dynamic_objects: dict[str, DynamicObjectData],
    ) -> dict[str, Skeleton]:  # type: ignore[valid-type]
        """Build a Skeleton for each dynamic object.

        For single-keypoint objects, nodes are named ``{name}_{slot}``.
        For multi-keypoint objects, nodes are named ``{name}_{slot}_{kp}``.

        Args:
            dynamic_objects: Mapping of object name to DynamicObjectData.

        Returns:
            Ordered dict mapping object name to its Skeleton.
        """
        skeletons: dict[str, Skeleton] = {}  # type: ignore[valid-type]
        for name, dyn_obj in dynamic_objects.items():
            max_count = dyn_obj.points.shape[1]
            n_keypoints = dyn_obj.points.shape[2]
            if n_keypoints == 1:
                nodes = [f"{name}_{slot}" for slot in range(max_count)]
            else:
                nodes = [
                    f"{name}_{slot}_{kp}" for slot in range(max_count) for kp in range(n_keypoints)
                ]
            skeletons[name] = Skeleton(name=name, nodes=nodes)
        return skeletons

    @staticmethod
    def _build_dynamic_object_pose_estimation(
        name: str,
        dyn_obj: DynamicObjectData,
        fps: int,
        skeleton: Skeleton,  # type: ignore[valid-type]
    ) -> PoseEstimation:
        """Build a PoseEstimation container for one dynamic object.

        Each slot/keypoint combination is stored as a PoseEstimationSeries with
        irregular timestamps corresponding to the sample indices.  Confidence of
        1.0 indicates the slot is occupied at that prediction; 0.0 means empty.

        Args:
            name: Name of the dynamic object (e.g. "fecal_boli").
            dyn_obj: DynamicObjectData with shape (n_predictions, max_count, n_keypoints, 2).
            fps: Frames per second used to convert sample indices to timestamps.
            skeleton: Skeleton built by :meth:`_build_dynamic_skeletons`.

        Returns:
            PoseEstimation container ready to add to the behavior module.
        """
        n_predictions, max_count, n_keypoints, _ = dyn_obj.points.shape
        timestamps = (dyn_obj.sample_indices / fps).tolist()
        series_list = []
        for slot in range(max_count):
            slot_confidence = (dyn_obj.counts > slot).astype(np.float64)
            for kp in range(n_keypoints):
                series_name = f"{name}_{slot}" if n_keypoints == 1 else f"{name}_{slot}_{kp}"
                description = f"Dynamic object '{name}' detection slot {slot}"
                if n_keypoints > 1:
                    description += f", keypoint {kp}"
                series_list.append(
                    PoseEstimationSeries(
                        name=series_name,
                        data=dyn_obj.points[:, slot, kp, :].astype(np.float64),
                        confidence=slot_confidence,
                        confidence_definition=_DYNAMIC_CONFIDENCE_DEFINITION,
                        description=description,
                        timestamps=timestamps,
                        unit="pixels",
                        reference_frame=_REFERENCE_FRAME,
                    )
                )
        return PoseEstimation(
            name=name,
            pose_estimation_series=series_list,
            description=f"Dynamic object: {name}",
            skeleton=skeleton,
            source_software="JABS",
        )

    @staticmethod
    def _read_dynamic_objects(
        pe_containers: dict[str, PoseEstimation],
        dynamic_object_names: list[str],
        dynamic_object_shapes: dict[str, list[int]],
        fps: int,
    ) -> dict[str, DynamicObjectData]:
        """Reconstruct dynamic_objects from PoseEstimation containers.

        Args:
            pe_containers: All PoseEstimation containers from the behavior module.
            dynamic_object_names: Names of dynamic objects recorded in jabs_metadata.
            dynamic_object_shapes: Mapping of name to [max_count, n_keypoints].
            fps: Frames per second used to convert timestamps back to sample indices.

        Returns:
            Mapping of object name to DynamicObjectData.
        """
        dynamic_objects: dict[str, DynamicObjectData] = {}
        for name in dynamic_object_names:
            if name not in pe_containers:
                logger.warning("Dynamic object %r not found in behavior module", name)
                continue
            pe = pe_containers[name]
            max_count, n_keypoints = dynamic_object_shapes[name]
            first_series = next(iter(pe.pose_estimation_series.values()))
            timestamps = np.array(first_series.timestamps[:])
            sample_indices = np.round(timestamps * fps).astype(np.int64)
            n_predictions = len(sample_indices)
            points = np.empty((n_predictions, max_count, n_keypoints, 2), dtype=np.float64)
            counts = np.zeros(n_predictions, dtype=np.int64)
            for slot in range(max_count):
                slot_confidence = None
                for kp in range(n_keypoints):
                    series_name = f"{name}_{slot}" if n_keypoints == 1 else f"{name}_{slot}_{kp}"
                    series = pe.pose_estimation_series[series_name]
                    points[:, slot, kp, :] = np.array(series.data[:])
                    if slot_confidence is None:
                        slot_confidence = np.array(series.confidence[:])
                if slot_confidence is not None:
                    counts += (slot_confidence > 0).astype(np.int64)
            dynamic_objects[name] = DynamicObjectData(
                points=points, counts=counts, sample_indices=sample_indices
            )
        return dynamic_objects

    @staticmethod
    def _read_static_objects(
        pe_containers: dict[str, PoseEstimation],
        static_names: list[str],
    ) -> dict[str, npt.NDArray[np.float64]]:
        """Reconstruct static_objects from PoseEstimation containers.

        Args:
            pe_containers: All PoseEstimation containers from the behavior module.
            static_names: Ordered list of static object container names from
                ``jabs_metadata``.

        Returns:
            Mapping of static object name to (N, 2) float64 array.
        """
        static_objects: dict[str, npt.NDArray[np.float64]] = {}
        for name in static_names:
            if name not in pe_containers:
                logger.warning("Static object %r listed in metadata but not found in file", name)
                continue
            series_items = sorted(
                pe_containers[name].pose_estimation_series.items(),
                key=lambda kv: int(kv[0].rsplit("_", 1)[-1]),
            )
            static_objects[name] = np.array(
                [np.array(series.data[0]) for _, series in series_items],
                dtype=np.float64,
            )  # shape (N, 2)
        return static_objects

    @staticmethod
    def _build_jabs_metadata(
        data: PoseData,
        identity_names: list[str],
        **extra,
    ) -> dict:
        meta = {
            "format_version": _JABS_NWB_FORMAT_VERSION,
            "cm_per_pixel": data.cm_per_pixel,
            "external_ids": data.external_ids,
            "identity_names": identity_names,
            "num_identities": data.points.shape[0],
            "subjects": data.subjects,
            "metadata": data.metadata,
        }
        meta["has_segmentation"] = data.segmentation_data is not None
        if data.static_objects:
            meta["static_object_names"] = list(data.static_objects.keys())
        if data.dynamic_objects:
            meta["dynamic_object_names"] = list(data.dynamic_objects.keys())
            meta["dynamic_object_shapes"] = {
                name: [dyn.points.shape[1], dyn.points.shape[2]]
                for name, dyn in data.dynamic_objects.items()
            }
        meta.update(extra)
        return meta

    @staticmethod
    def _identity_name(data: PoseData, index: int) -> str:
        if data.external_ids is not None:
            return sanitize_identity_name(data.external_ids[index])
        return f"subject_{index + 1}"

    @staticmethod
    def _identity_file_path(base_path: Path, identity_name: str) -> Path:
        return base_path.with_stem(f"{base_path.stem}_{identity_name}")


def sanitize_identity_name(name: str) -> str:
    """Sanitize an external ID for use as an NWB/HDF5 container name.

    Strips leading/trailing whitespace and replaces any character that is not
    alphanumeric, underscore, or hyphen with an underscore. Public so a caller
    choosing identity names can predict the name the writer will give a container,
    rather than reimplementing this and drifting from it.

    Args:
        name: The external ID to sanitize.

    Returns:
        The sanitized name.

    Raises:
        ValueError: If the name is empty or whitespace-only.
    """
    name = name.strip()
    if not name:
        raise ValueError("Identity name cannot be empty or whitespace-only")
    return re.sub(r"[^A-Za-z0-9_\-]", "_", name)


def subject_value_is_absent(value: object) -> bool:
    """Return whether a subject metadata value counts as not supplied.

    ``None`` and a blank or whitespace-only string both mean "not supplied". This
    is the single definition shared by the writer and by pre-flight validation:
    when the two disagree, a value can pass validation and still be written as an
    empty field that a downstream validator rejects, or crash the write outright.

    Args:
        value: A raw value from a subject metadata dict.

    Returns:
        True when the value should be treated as though the key were absent.
    """
    if value is None:
        return True
    return isinstance(value, str) and not value.strip()


class IdentitySubject(NamedTuple):
    """One identity's NWB container name and the subject metadata resolved for it.

    Attributes:
        identity_name: Sanitized NWB container name for the identity.
        lookup_keys: The keys of ``PoseData.subjects`` that resolve to this
            identity, in the order the writer tries them.
        matched_key: The one key the writer actually reads metadata from, or None
            when ``PoseData.subjects`` has no entry for this identity. A supplied
            key that is no identity's ``matched_key`` contributes nothing to the
            output - including a key shadowed by a higher-precedence one.
        metadata: The metadata the writer will use, or an empty dict when
            ``PoseData.subjects`` has no entry for this identity.
    """

    identity_name: str
    lookup_keys: tuple[str, ...]
    matched_key: str | None
    metadata: dict


def resolve_identity_subjects(data: PoseData) -> list[IdentitySubject]:
    """Resolve each identity's container name and subject metadata, in identity order.

    Shares :class:`PoseNWBAdapter`'s name-sanitizing and metadata-lookup logic so
    callers can inspect what the writer *will* resolve without writing a file -
    for example to validate subject metadata against an archive's requirements
    before any output is produced. Requires no NWB dependencies.

    Args:
        data: The pose data whose identities and ``subjects`` are resolved.

    Returns:
        One :class:`IdentitySubject` per identity, ordered by identity index.
    """
    subjects = data.subjects or {}
    resolved: list[IdentitySubject] = []
    for index in range(data.points.shape[0]):
        identity_name = PoseNWBAdapter._identity_name(data, index)
        raw_key, metadata = PoseNWBAdapter._resolve_subject(data, index, identity_name)
        keys = (raw_key,) if raw_key == identity_name else (raw_key, identity_name)
        # Same precedence _resolve_subject applies: the raw external ID, then the
        # sanitized name. Only the first hit is read, so the other is shadowed.
        matched_key = next((key for key in keys if key in subjects), None)
        resolved.append(IdentitySubject(identity_name, keys, matched_key, metadata))
    return resolved


def _json_default(obj):
    """Handle non-JSON-serializable types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, datetime.datetime):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
