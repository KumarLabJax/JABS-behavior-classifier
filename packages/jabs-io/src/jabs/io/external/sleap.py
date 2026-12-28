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
            whose nodes are all in the skeleton is used.
        num_animals: Number of animals in the video. Needed when there is more than
            one track and no track map.
        track_map: Track names for each animal name, for tracking that has more
            tracks than animals. Tracks not named are dropped.
        frame_count: Number of video frames. When None, the count the SLEAP file
            records, else the last labeled frame.
        fps: Frame rate of the video, if known.
        cm_per_pixel: Scale of the video, if known.
        frame_size: Video width and height in pixels, if known.

    Returns:
        What was written and what was left out.

    Raises:
        MissingOptionalDependencyError: If sleap-io is not installed.
        SleapConversionError: If the file or the options cannot be used.
    """
    labels = _load(sleap_path)
    warnings: list[str] = []
    video, labeled_frames = _single_video(labels)
    nodes = _single_skeleton(labeled_frames)
    mapping = _resolve_keypoints(keypoints, nodes)
    tracking = _collect_tracks(labeled_frames)
    groups, animal_names, dropped = _resolve_identities(tracking, num_animals, track_map)

    recorded_count, recorded_size = _recorded_shape(video)
    frame_size = frame_size or recorded_size
    last_frame = max(max(frames) for frames in tracking.frames)
    if frame_count is None:
        frame_count = recorded_count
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
        warnings.append("the frame rate is unknown; JABS will assume 30 frames per second")

    points, confidence = _pose_arrays(tracking, groups, mapping, nodes, frame_count)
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
            filename=_video_name(video),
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


def _single_video(
    labels: "sleap_io.Labels",
) -> tuple["sleap_io.Video", list["sleap_io.LabeledFrame"]]:
    """Return the one video with instances, and its labeled frames."""
    labeled = [frame for frame in labels if len(frame.instances) > 0]
    if not labeled:
        raise SleapConversionError("the SLEAP file has no instances")
    videos = {id(frame.video): frame.video for frame in labeled}
    if len(videos) > 1:
        names = ", ".join(sorted(str(_video_name(video)) for video in videos.values()))
        raise SleapConversionError(
            f"the SLEAP file has tracking for {len(videos)} videos ({names}); a pose file "
            "describes one. Export each video to its own .slp file first."
        )
    return labeled[0].video, labeled


def _single_skeleton(frames: Sequence["sleap_io.LabeledFrame"]) -> list[str]:
    """Return the node names of the one skeleton the instances use."""
    skeletons = {
        id(instance.skeleton): instance.skeleton
        for frame in frames
        for instance in frame.instances
    }
    if len(skeletons) > 1:
        raise SleapConversionError("the instances use more than one skeleton")
    return list(next(iter(skeletons.values())).node_names)


def _resolve_keypoints(
    keypoints: Mapping[str, str] | None, nodes: Sequence[str]
) -> dict[str, str]:
    """Return a checked mapping from JABS keypoint name to SLEAP node name."""
    if keypoints is None:
        for preset in KEYPOINT_PRESETS.values():
            if set(preset.values()) <= set(nodes):
                return dict(preset)
        raise SleapConversionError(
            f"no built-in keypoint mapping fits this skeleton. Supply one from JABS keypoints "
            f"({', '.join(_KEYPOINTS)}) to its nodes ({', '.join(nodes)})."
        )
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
    body = [name for name in keypoints if name not in TAIL_KEYPOINTS]
    if len(body) < _MIN_BODY_KEYPOINTS:
        raise SleapConversionError(
            f"only {len(body)} keypoints are mapped besides {' and '.join(TAIL_KEYPOINTS)}; JABS "
            f"needs {_MIN_BODY_KEYPOINTS} to use a frame"
        )
    return dict(keypoints)


def _collect_tracks(frames: Sequence["sleap_io.LabeledFrame"]) -> _Tracking:
    """Group instances by track.

    A user-labeled instance replaces a predicted one of the same track, as in SLEAP.
    Untracked instances are accepted only when no frame has more than one instance,
    where they can only be one animal.
    """
    if all(instance.track is None for frame in frames for instance in frame.instances):
        single: dict[int, sleap_io.Instance] = {}
        for frame in frames:
            instances = frame.user_instances or frame.predicted_instances
            if len(instances) > 1:
                raise SleapConversionError(
                    f"frame {frame.frame_idx} has {len(instances)} instances and none has a "
                    "track. Run tracking in SLEAP first."
                )
            single[frame.frame_idx] = instances[0]
        return _Tracking(("untracked",), (single,))

    names: dict[int, str] = {}
    by_track: dict[int, dict[int, sleap_io.Instance]] = {}
    untracked = 0
    for frame in frames:
        for instances in (frame.user_instances, frame.predicted_instances):
            seen: set[int] = set()
            for instance in instances:
                if instance.track is None:
                    untracked += 1
                    continue
                key = id(instance.track)
                if key in seen:
                    raise SleapConversionError(
                        f"frame {frame.frame_idx} has track {instance.track.name!r} twice"
                    )
                seen.add(key)
                names[key] = str(instance.track.name)
                by_track.setdefault(key, {}).setdefault(frame.frame_idx, instance)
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
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Return points ``(frame, slot, 12, xy)`` and confidence ``(frame, slot, 12)``.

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
                xy = instance.numpy()[sources]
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


def _recorded_shape(video: "sleap_io.Video") -> tuple[int | None, tuple[int, int] | None]:
    """Return the frame count and (width, height) the SLEAP file records, if any."""
    shape = video.shape or video.backend_metadata.get("shape")
    if not shape or any(length is None for length in shape[:3]):
        return None, None
    frames, height, width = (int(length) for length in shape[:3])
    return frames, (width, height)


def _video_name(video: "sleap_io.Video") -> str | None:
    """Return the video's file name; SLEAP keeps the path of the machine it ran on."""
    filename = video.filename
    if not isinstance(filename, str):
        return None
    return re.split(r"[\\/]", filename)[-1]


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


def _read_json_object(path: Path, what: str) -> dict[str, Any]:
    """Read a JSON object, reporting any problem as a conversion error."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SleapConversionError(f"cannot read {what} {path}: {e}") from e
    if not isinstance(data, dict):
        raise SleapConversionError(f"{path}: a {what} must be a JSON object")
    return data
