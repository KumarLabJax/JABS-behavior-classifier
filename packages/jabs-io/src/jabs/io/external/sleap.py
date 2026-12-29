"""Conversion of SLEAP tracking (``.slp``) to the unified JABS pose file.

SLEAP files are read with ``sleap-io`` (the ``sleap`` extra). sleap-io's own JABS
writer is not used: it writes only the legacy formats, stores keypoints in the
skeleton's node order whatever the nodes are called, and numbers identities by
track even when one animal was split over several.

Nothing here guesses. A skeleton whose nodes cannot be mapped by name, or tracking
with more tracks than animals, is refused with a message that says what to supply.
"""

import json
import logging
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from jabs.core.exceptions import MissingOptionalDependencyError
from jabs.core.pose_skeleton import MINIMUM_CONFIDENCE, TAIL_KEYPOINTS, KeypointIndex
from jabs.core.utils import hash_file
from jabs.io.internal.pose_file import (
    Component,
    HistoryEntry,
    PoseFile,
    Provenance,
    ProvenanceRecord,
    VideoInfo,
    write_pose_file,
)
from jabs.io.internal.pose_file.skeletons import JABS_MOUSE12, jabs_mouse12

if TYPE_CHECKING:
    import sleap_io

logger = logging.getLogger(__name__)

_TOOL = "jabs-io sleap converter"
_PROVENANCE = "sleap"
_KEYPOINTS = tuple(keypoint.name for keypoint in KeypointIndex)
_MIN_BODY_KEYPOINTS = 3
_MAX_LISTED_TRACKS = 20

KEYPOINT_PRESETS: dict[str, dict[str, str]] = {
    "jabs": {name: name for name in _KEYPOINTS},
    "mice_hc": {
        "NOSE": "nose1",
        "LEFT_EAR": "earL1",
        "RIGHT_EAR": "earR1",
        "BASE_TAIL": "tailstart1",
        "TIP_TAIL": "tailend1",
    },
    # the example clip published with mice_hc names the same nodes differently
    "mice_hc_clip": {
        "NOSE": "snout",
        "LEFT_EAR": "earL",
        "RIGHT_EAR": "earR",
        "BASE_TAIL": "tb",
        "TIP_TAIL": "tt",
    },
}
"""Named keypoint mappings, each from JABS keypoint name to SLEAP node name."""


class SleapConversionError(ValueError):
    """A SLEAP file cannot be converted as it is, or with the options given."""


@dataclass(frozen=True)
class SleapConversionReport:
    """What a conversion wrote and what it left out.

    Attributes:
        frame_count: Number of frames in the pose file.
        identities: For each identity, the SLEAP track names it was built from.
        missing_keypoints: JABS keypoints the skeleton has no node for.
        unused_nodes: SLEAP nodes with no JABS keypoint.
        dropped_tracks: Tracks left out by the track map.
        warnings: Problems that did not stop the conversion.
    """

    frame_count: int
    identities: tuple[tuple[str, ...], ...]
    missing_keypoints: tuple[str, ...]
    unused_nodes: tuple[str, ...]
    dropped_tracks: tuple[str, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class _Tracking:
    """The instances of one video, grouped by track.

    Attributes:
        names: Track names.
        frames: For each track, its instances by frame index.
    """

    names: tuple[str, ...]
    frames: tuple[dict[int, "sleap_io.Instance"], ...]


@dataclass(frozen=True)
class _Frame:
    """The instances of one video frame.

    Attributes:
        index: Frame number, counting from 0.
        user: Instances labeled by a person.
        predicted: Instances SLEAP predicted.
    """

    index: int
    user: tuple["sleap_io.Instance", ...]
    predicted: tuple["sleap_io.Instance", ...]


@dataclass(frozen=True)
class _Recording:
    """The whole video that was tracked, as far as the SLEAP file describes it.

    SLEAP may have been given only part of it: some frames, embedded in the SLEAP
    file, or a crop. This describes the video those came from.

    Attributes:
        path: Path of the video on the machine SLEAP ran on.
        dataset: The video's dataset, if ``path`` is an HDF5 file, which can hold several.
        frame_count: Number of frames.
        frame_size: Width and height in pixels.
        fps: Frame rate.
        origin: Position in the video of the point SLEAP calls (0, 0).
    """

    path: str | None
    dataset: str | None
    frame_count: int | None
    frame_size: tuple[int, int] | None
    fps: float | None
    origin: tuple[int, int]

    @property
    def filename(self) -> str | None:
        """The video's file name, without the folder it was in."""
        return None if self.path is None else re.split(r"[\\/]", self.path)[-1]


def convert_sleap(
    sleap_path: Path,
    output_path: Path,
    *,
    keypoints: Mapping[str, str] | None = None,
    num_animals: int | None = None,
    track_map: Mapping[str, Sequence[str]] | None = None,
    frame_count: int | None = None,
    fps: float | None = None,
    cm_per_pixel: float | None = None,
    frame_size: tuple[int, int] | None = None,
) -> SleapConversionReport:
    """Convert a SLEAP ``.slp`` file to a unified JABS pose file.

    Args:
        sleap_path: The SLEAP file. It must describe one video and one skeleton.
        output_path: The pose file to write. An existing file is replaced.
        keypoints: SLEAP node name for each JABS keypoint name. Keypoints left out
            are written as missing. When None, a mapping in ``KEYPOINT_PRESETS``
            whose nodes are all in the skeleton is used. The ``jabs`` preset, whose
            nodes are the JABS names, also fits a skeleton that lacks some of them.
        num_animals: Number of animals in the video. Needed when there is more than
            one track and no track map.
        track_map: Track names for each animal name, for tracking that has more
            tracks than animals. Tracks not named are dropped.
        frame_count: Number of video frames. When None, the count the SLEAP file
            records, else the last labeled frame.
        fps: Frame rate of the video. When None, the rate the SLEAP file records.
        cm_per_pixel: Scale of the video, if known.
        frame_size: Video width and height in pixels. When None, the size the SLEAP
            file records. It must not differ from that size.

    Returns:
        What was written and what was left out.

    Raises:
        MissingOptionalDependencyError: If sleap-io is not installed.
        SleapConversionError: If the file or the options cannot be used.
        OSError: If the pose file cannot be written.
    """
    for value, what in ((fps, "frame rate"), (cm_per_pixel, "scale")):
        if value is not None and not _is_positive(value):
            raise SleapConversionError(f"the {what} must be finite and positive, not {value}")
    labels = _load(sleap_path)
    warnings: list[str] = []
    recording, labeled_frames = _single_video(labels)
    nodes = _single_skeleton(labeled_frames)
    mapping = _resolve_keypoints(keypoints, nodes)
    tracking = _collect_tracks(_merge_frames(labeled_frames))
    groups, animal_names, dropped = _resolve_identities(tracking, num_animals, track_map)
    if num_animals is not None and len(groups) < num_animals:
        warnings.append(
            f"there {'is' if len(groups) == 1 else 'are'} only {len(groups)} "
            f"track{'' if len(groups) == 1 else 's'} for {num_animals} animals"
        )

    if frame_size is None:
        frame_size = recording.frame_size
    elif recording.frame_size is not None and frame_size != recording.frame_size:
        raise SleapConversionError(
            f"the video is {frame_size[0]}x{frame_size[1]} pixels but the one SLEAP tracked is "
            f"{recording.frame_size[0]}x{recording.frame_size[1]}, so the keypoints do not fit it. "
            "Use the video that was tracked."
        )
    last_frame = max(max(frames) for frames in tracking.frames)
    if frame_count is None:
        frame_count = recording.frame_count
    elif recording.frame_count is not None and frame_count != recording.frame_count:
        warnings.append(
            f"the SLEAP file says the video has {recording.frame_count} frames; using {frame_count}"
        )
    if frame_count is None:
        frame_count = last_frame + 1
        warnings.append(
            f"the video's frame count is unknown; using the last labeled frame ({frame_count} "
            "frames). JABS needs it to match the video."
        )
    if frame_count <= last_frame:
        raise SleapConversionError(
            f"the video has {frame_count} frames but {sleap_path.name} has tracking on frame "
            f"{last_frame} (counting from 0)"
        )
    if fps is None:
        fps = recording.fps
    if fps is None:
        warnings.append("the frame rate is unknown; JABS will assume 30 frames per second")

    points, confidence = _pose_arrays(
        tracking, groups, mapping, nodes, frame_count, recording.origin
    )
    missing = tuple(name for name in _KEYPOINTS if name not in mapping)
    unused = tuple(node for node in nodes if node not in mapping.values())
    pose_file = _build_pose_file(
        points,
        confidence,
        video=VideoInfo(
            frame_count=frame_count,
            width=frame_size[0] if frame_size else None,
            height=frame_size[1] if frame_size else None,
            fps=fps,
            cm_per_pixel=cm_per_pixel,
            cm_per_pixel_source=None if cm_per_pixel is None else "manually_set",
            filename=recording.filename,
        ),
        animal_names=animal_names,
        provenance=_provenance(
            sleap_path,
            sleap_version=str(labels.provenance.get("sleap_version", "unknown")),
            mapping=mapping,
            identities=[[tracking.names[i] for i in group] for group in groups],
            dropped=(
                *(f"SLEAP node {node}" for node in unused),
                *(f"SLEAP track {name}" for name in dropped),
            ),
        ),
    )
    write_pose_file(pose_file, output_path)
    logger.info("converted %s to %s", sleap_path, output_path)
    return SleapConversionReport(
        frame_count=frame_count,
        identities=tuple(tuple(tracking.names[i] for i in group) for group in groups),
        missing_keypoints=missing,
        unused_nodes=unused,
        dropped_tracks=dropped,
        warnings=tuple(warnings),
    )


def _load(path: Path) -> "sleap_io.Labels":
    """Read a ``.slp`` file without opening the videos it refers to."""
    try:
        import sleap_io
    except ImportError as e:
        raise MissingOptionalDependencyError(
            "sleap-io is required to read SLEAP files. Install with: pip install 'jabs-io[sleap]'",
            extra="sleap",
        ) from e
    if path.suffix != ".slp":
        raise SleapConversionError(f"{path.name} is not a SLEAP .slp file")
    try:
        return sleap_io.load_slp(str(path), open_videos=False)
    except (OSError, KeyError, ValueError) as e:
        raise SleapConversionError(f"cannot read {path.name} as a SLEAP file: {e}") from e


def _is_positive(value: float) -> bool:
    """Return whether a rate or scale is one a pose file can hold."""
    return math.isfinite(value) and value > 0


def _single_video(
    labels: "sleap_io.Labels",
) -> tuple[_Recording, list["sleap_io.LabeledFrame"]]:
    """Return the one video with instances, and its labeled frames.

    A file can list the same video more than once. Entries are the same video when they
    have the same path and dataset, and the same crop, since keypoints are relative to it.
    """
    labeled = [frame for frame in labels if len(frame.instances) > 0]
    if not labeled:
        raise SleapConversionError("the SLEAP file has no instances")
    videos: dict[tuple[object, ...], _Recording] = {}
    for video in {id(frame.video): frame.video for frame in labeled}.values():
        recording = _recording(video)
        same = id(video) if recording.path is None else recording.path
        videos.setdefault((same, recording.dataset, recording.origin), recording)
    if len(videos) > 1:
        names = ", ".join(sorted(str(video.filename) for video in videos.values()))
        raise SleapConversionError(
            f"the SLEAP file has tracking for {len(videos)} videos ({names}); a pose file "
            "describes one. Export each video to its own .slp file first."
        )
    return next(iter(videos.values())), labeled


def _single_skeleton(frames: Sequence["sleap_io.LabeledFrame"]) -> list[str]:
    """Return the node names of the one skeleton the instances use.

    Skeletons with the same nodes in the same order are the same.
    """
    skeletons = {
        id(instance.skeleton): instance.skeleton
        for frame in frames
        for instance in frame.instances
    }
    nodes = {tuple(skeleton.node_names) for skeleton in skeletons.values()}
    if len(nodes) > 1:
        raise SleapConversionError("the instances use more than one skeleton")
    return list(nodes.pop())


def _resolve_keypoints(
    keypoints: Mapping[str, str] | None, nodes: Sequence[str]
) -> dict[str, str]:
    """Return a checked mapping from JABS keypoint name to SLEAP node name."""
    # with JABS names there is nothing to map, so a name that is absent is just missing
    jabs_names = {name: name for name in _KEYPOINTS if name in nodes}
    if keypoints is None:
        for preset in KEYPOINT_PRESETS.values():
            if set(preset.values()) <= set(nodes):
                return dict(preset)
        if len(_body_keypoints(jabs_names)) >= _MIN_BODY_KEYPOINTS:
            return jabs_names
        raise SleapConversionError(
            f"no built-in keypoint mapping fits this skeleton. Supply one from JABS keypoints "
            f"({', '.join(_KEYPOINTS)}) to its nodes ({', '.join(nodes)})."
        )
    if keypoints == KEYPOINT_PRESETS["jabs"]:
        keypoints = jabs_names
    unknown = sorted(set(keypoints) - set(_KEYPOINTS))
    if unknown:
        raise SleapConversionError(
            f"not JABS keypoints: {', '.join(unknown)}. JABS has {', '.join(_KEYPOINTS)}."
        )
    absent = sorted(set(keypoints.values()) - set(nodes))
    if absent:
        raise SleapConversionError(
            f"the skeleton has no node named {', '.join(absent)}. Its nodes are "
            f"{', '.join(nodes)}."
        )
    repeated = sorted(node for node, n in Counter(keypoints.values()).items() if n > 1)
    if repeated:
        raise SleapConversionError(f"mapped to more than one keypoint: {', '.join(repeated)}")
    body = _body_keypoints(keypoints)
    if len(body) < _MIN_BODY_KEYPOINTS:
        raise SleapConversionError(
            f"only {len(body)} keypoints are mapped besides {' and '.join(TAIL_KEYPOINTS)}; JABS "
            f"needs {_MIN_BODY_KEYPOINTS} to use a frame"
        )
    return dict(keypoints)


def _body_keypoints(keypoints: Mapping[str, str]) -> list[str]:
    """Return the mapped keypoints that count toward the minimum JABS needs."""
    return [name for name in keypoints if name not in TAIL_KEYPOINTS]


def _merge_frames(frames: Sequence["sleap_io.LabeledFrame"]) -> list[_Frame]:
    """Return one entry per video frame, in order.

    A file can hold several records of a frame, e.g. predictions and corrections that
    were merged into it.
    """
    records: dict[int, list[sleap_io.LabeledFrame]] = {}
    for frame in frames:
        records.setdefault(int(frame.frame_idx), []).append(frame)
    return [
        _Frame(
            index=index,
            user=tuple(i for record in records[index] for i in record.user_instances),
            predicted=tuple(i for record in records[index] for i in record.predicted_instances),
        )
        for index in sorted(records)
    ]


def _collect_tracks(frames: Sequence[_Frame]) -> _Tracking:
    """Group instances by track.

    A user-labeled instance replaces a predicted one of the same track, as in SLEAP.
    Untracked instances are accepted only when no frame has more than one instance,
    where they can only be one animal.
    """
    if all(i.track is None for frame in frames for i in (*frame.user, *frame.predicted)):
        single: dict[int, sleap_io.Instance] = {}
        for frame in frames:
            # one of each kind is a prediction and its correction
            count = max(len(frame.user), len(frame.predicted))
            if count > 1:
                raise SleapConversionError(
                    f"frame {frame.index} has {count} instances and none has a track. Run "
                    "tracking in SLEAP first."
                )
            single[frame.index] = (*frame.user, *frame.predicted)[0]
        return _Tracking(("untracked",), (single,))

    names: dict[int, str] = {}
    by_track: dict[int, dict[int, sleap_io.Instance]] = {}
    untracked = 0
    for frame in frames:
        for instances in (frame.user, frame.predicted):
            seen: set[int] = set()
            for instance in instances:
                if instance.track is None:
                    untracked += 1
                    continue
                key = id(instance.track)
                if key in seen:
                    raise SleapConversionError(
                        f"frame {frame.index} has track {instance.track.name!r} twice"
                    )
                seen.add(key)
                names[key] = str(instance.track.name)
                by_track.setdefault(key, {}).setdefault(frame.index, instance)
    if untracked:
        raise SleapConversionError(
            f"{untracked} instances have no track. Assign or delete them in SLEAP first."
        )
    return _Tracking(tuple(names[key] for key in by_track), tuple(by_track.values()))


def _resolve_identities(
    tracking: _Tracking,
    num_animals: int | None,
    track_map: Mapping[str, Sequence[str]] | None,
) -> tuple[list[list[int]], list[str] | None, tuple[str, ...]]:
    """Decide which tracks make up each identity.

    Returns:
        The track indexes of each identity, the animals' names when a track map
        gives them, and the names of the tracks left out.
    """
    if track_map is not None:
        return _apply_track_map(tracking, num_animals, track_map)
    if num_animals is None:
        if len(tracking.names) > 1:
            raise SleapConversionError(
                f"there are {len(tracking.names)} tracks; say how many animals are in the video, "
                "so that a fragment or a false detection is not taken for an animal.\n"
                f"{_track_table(tracking)}"
            )
        num_animals = 1
    if len(tracking.names) > num_animals:
        raise SleapConversionError(
            f"there are {len(tracking.names)} tracks for {num_animals} animals, so at least one "
            "track is a fragment or a false detection. Fix the tracks in SLEAP, or supply a "
            f"track map saying which tracks are each animal.\n{_track_table(tracking)}"
        )
    return [[i] for i in range(len(tracking.names))], None, ()


def _apply_track_map(
    tracking: _Tracking, num_animals: int | None, track_map: Mapping[str, Sequence[str]]
) -> tuple[list[list[int]], list[str], tuple[str, ...]]:
    """Group tracks as a track map says, refusing one that cannot be right."""
    if not track_map:
        raise SleapConversionError("the track map names no animals")
    if num_animals is not None and len(track_map) != num_animals:
        raise SleapConversionError(
            f"the track map has {len(track_map)} animals but {num_animals} were expected"
        )
    copies = Counter(tracking.names)
    groups: list[list[int]] = []
    used: set[str] = set()
    for animal, names in track_map.items():
        if not names:
            raise SleapConversionError(f"the track map gives {animal!r} no tracks")
        group: list[int] = []
        frames: set[int] = set()
        for name in names:
            if copies[name] != 1:
                problem = "no track is" if copies[name] == 0 else "more than one track is"
                raise SleapConversionError(
                    f"track map: {problem} named {name!r}\n{_track_table(tracking)}"
                )
            if name in used:
                raise SleapConversionError(f"track map: track {name!r} is used twice")
            index = tracking.names.index(name)
            overlap = frames & tracking.frames[index].keys()
            if overlap:
                raise SleapConversionError(
                    f"track map: the tracks of {animal!r} overlap (track {name!r}, frame "
                    f"{min(overlap)}), so they cannot be one animal"
                )
            used.add(name)
            frames |= tracking.frames[index].keys()
            group.append(index)
        groups.append(group)
    dropped = tuple(name for name in tracking.names if name not in used)
    return groups, list(track_map), dropped


def _track_table(tracking: _Tracking) -> str:
    """List the tracks, longest first, with their frame ranges."""
    order = sorted(range(len(tracking.names)), key=lambda i: -len(tracking.frames[i]))
    lines = [
        f"  {tracking.names[i]!r}: {len(tracking.frames[i])} frames, "
        f"{min(tracking.frames[i])} to {max(tracking.frames[i])}"
        for i in order[:_MAX_LISTED_TRACKS]
    ]
    if len(order) > _MAX_LISTED_TRACKS:
        lines.append(f"  and {len(order) - _MAX_LISTED_TRACKS} shorter tracks")
    return "\n".join(["Tracks:", *lines])


def _pose_arrays(
    tracking: _Tracking,
    groups: Sequence[Sequence[int]],
    mapping: Mapping[str, str],
    nodes: Sequence[str],
    frame_count: int,
    origin: tuple[int, int],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Return points ``(frame, slot, 12, xy)`` and confidence ``(frame, slot, 12)``.

    ``origin`` is added to every point (see :class:`_Recording`).
    A keypoint without a coordinate or with a score of 0 is NaN with confidence 0.
    Labels made by a person have no score and get confidence 1.
    """
    shape = (frame_count, len(groups), len(_KEYPOINTS))
    points = np.full((*shape, 2), np.nan, dtype=np.float32)
    confidence = np.zeros(shape, dtype=np.float32)
    targets = [_KEYPOINTS.index(name) for name in mapping]
    sources = [nodes.index(node) for node in mapping.values()]
    for slot, group in enumerate(groups):
        for track in group:
            for frame, instance in tracking.frames[track].items():
                xy = instance.numpy()[sources] + origin
                # only a predicted instance's points carry a score
                fields = instance.points.dtype.names or ()
                scores = (
                    np.asarray(instance.points["score"], dtype=np.float64)[sources]
                    if "score" in fields
                    else np.ones(len(sources))
                )
                present = np.isfinite(xy).all(axis=-1) & (scores > 0)
                points[frame, slot, targets] = np.where(present[:, None], xy, np.nan)
                confidence[frame, slot, targets] = np.where(present, scores, 0)
    return points, confidence


def _build_pose_file(
    points: npt.NDArray[np.float32],
    confidence: npt.NDArray[np.float32],
    *,
    video: VideoInfo,
    animal_names: Sequence[str] | None,
    provenance: Provenance,
) -> PoseFile:
    """Assemble the pose file; each slot is one identity."""
    axes = ("frame", "slot", "keypoint")
    keypoint: dict[str, Any] = {"skeleton": JABS_MOUSE12, "provenance": _PROVENANCE}
    components = [
        Component(
            id="jabs.pose.points",
            axes=(*axes, "coord"),
            data=points,
            missing={"policy": "nan"},
            units="pixel",
            coord_order="xy",
            **keypoint,
        ),
        Component(
            id="jabs.pose.confidence",
            axes=axes,
            data=confidence,
            missing={"policy": "none"},
            units="unitless",
            **keypoint,
        ),
        Component(
            id="jabs.pose.point_valid",
            axes=axes,
            data=confidence > MINIMUM_CONFIDENCE,
            missing={"policy": "none"},
            **keypoint,
        ),
        Component(
            id="jabs.pose.slot_occupied",
            axes=("frame", "slot"),
            data=(confidence > 0).any(axis=-1),
            missing={"policy": "none"},
            provenance=_PROVENANCE,
        ),
    ]
    if animal_names is not None:
        components.append(
            Component(
                id="jabs.identity.external_ids",
                axes=("identity",),
                data=np.array(animal_names, dtype=object),
                missing={"policy": "none"},
                provenance=_PROVENANCE,
            )
        )
    slots = points.shape[1]
    return PoseFile(
        dimensions={"frame": video.frame_count, "slot": slots, "identity": slots},
        video=video,
        skeletons={JABS_MOUSE12: jabs_mouse12()},
        components=tuple(components),
        provenance=provenance,
    )


def _provenance(
    sleap_path: Path,
    *,
    sleap_version: str,
    mapping: Mapping[str, str],
    identities: Sequence[Sequence[str]],
    dropped: tuple[str, ...],
) -> Provenance:
    """Record where the pose came from and every choice the conversion made."""
    now = datetime.now(UTC).isoformat()
    return Provenance(
        records={
            _PROVENANCE: ProvenanceRecord(
                producer="sleap",
                version=sleap_version,
                created=now,
                parameters={"confidence_threshold": MINIMUM_CONFIDENCE},
            )
        },
        history=(
            HistoryEntry(
                operation="convert",
                tool=_TOOL,
                version=_package_version("jabs-io"),
                time=now,
                source={"format": "sleap.slp", "filename": sleap_path.name},
                synthesized=("jabs.pose.point_valid", "jabs.pose.slot_occupied"),
                dropped=dropped,
                extra={
                    "source_hash": hash_file(sleap_path),
                    "sleap_io_version": _package_version("sleap-io"),
                    "keypoints": dict(mapping),
                    "identity_tracks": [list(names) for names in identities],
                },
            ),
        ),
    )


def _recording(video: "sleap_io.Video") -> _Recording:
    """Describe the whole video that ``video`` is, or is a part of.

    Embedded images are only the labeled frames, but keep their frame numbers in the
    video they came from, and a crop keeps its position. Both refer to their source.
    """
    fps = video.fps
    origin: tuple[int, int] | None = None
    while True:
        # a video that is a SLEAP file is images embedded in it: only sleap-io records
        # that it has them, SLEAP itself does not
        embedded = bool(video.backend_metadata.get("has_embedded_images")) or str(
            video.filename
        ).endswith(".slp")
        if origin is None and video.is_cropped:
            # already relative to the whole video, even for a crop of a crop
            origin = (int(video.crop_rect[0]), int(video.crop_rect[1]))
        if video.source_video is None or not (embedded or video.is_cropped):
            break
        video = video.source_video

    shape = video.backend_metadata.get("source_shape") if video.is_cropped else video.shape
    frame_count, height, width = (int(n) if n else None for n in (*(shape or ()), 0, 0, 0)[:3])
    fps = video.fps or fps
    return _Recording(
        # SLEAP keeps the path of the machine it ran on; a list of images has no one path
        path=video.filename if isinstance(video.filename, str) and not embedded else None,
        dataset=video.backend_metadata.get("dataset") or None,
        frame_count=None if embedded else frame_count,
        frame_size=(width, height) if width and height else None,
        fps=float(fps) if fps and _is_positive(fps) else None,
        origin=origin or (0, 0),
    )


def _package_version(package: str) -> str:
    """Return an installed package's version, or ``"unknown"``."""
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def load_keypoint_mapping(source: str) -> dict[str, str]:
    """Return a preset by name, or read a mapping from a JSON file.

    Args:
        source: A name in ``KEYPOINT_PRESETS``, or the path of a JSON object from
            JABS keypoint name to SLEAP node name.

    Returns:
        The mapping. Names are checked against a skeleton only when it is used.

    Raises:
        SleapConversionError: If the file cannot be read or is not such an object.
    """
    if source in KEYPOINT_PRESETS:
        return dict(KEYPOINT_PRESETS[source])
    data = _read_json_object(Path(source), "keypoint mapping")
    if not all(isinstance(node, str) for node in data.values()):
        raise SleapConversionError(f"{source}: every keypoint must map to one node name")
    return data


def load_track_map(path: Path) -> dict[str, list[str]]:
    """Read a track map from a JSON file.

    Args:
        path: A JSON object from animal name to a list of SLEAP track names.

    Returns:
        The track map.

    Raises:
        SleapConversionError: If the file cannot be read or is not such an object.
    """
    data = _read_json_object(path, "track map")
    for names in data.values():
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise SleapConversionError(f"{path}: every animal must map to a list of track names")
    return data


def _object_without_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object, refusing a repeated name instead of keeping only its last value."""
    repeated = [name for name, n in Counter(name for name, _ in pairs).items() if n > 1]
    if repeated:
        raise ValueError(f"{repeated[0]!r} is repeated")
    return dict(pairs)


def _read_json_object(path: Path, what: str) -> dict[str, Any]:
    """Read a JSON object, reporting any problem as a conversion error."""
    try:
        data = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_object_without_repeats
        )
    except (OSError, ValueError) as e:
        raise SleapConversionError(f"cannot read {what} {path}: {e}") from e
    if not isinstance(data, dict):
        raise SleapConversionError(f"{path}: a {what} must be a JSON object")
    return data
