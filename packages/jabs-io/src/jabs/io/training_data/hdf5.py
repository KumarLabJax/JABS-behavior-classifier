"""HDF5 layout of a JABS training data file.

A training data file holds the labeled features of a JABS project, so a
classifier can be trained from them outside the project. A binary file holds
one behavior's labels; a multi-class file holds one label vector per class.

Layout::

    / (root)
      attrs: format_version, feature_version, file_version (deprecated),
             app_version, pose_capabilities, classifier_type, training_seed,
             and behavior (binary) or classifier_mode="multiclass" (multi-class)
      settings/ (group)                project settings, nested at most one level
      features/per_frame/<feature>     one dataset per per-frame feature
      features/window/<feature>        one dataset per window feature
      group                            cross-validation group id per row
      label                            label per row (binary)
      class_names                      class name per class index (multi-class)
      labels/<class index>             label per row, one dataset per class (multi-class)
      group_mapping/<group>/identity
      group_mapping/<group>/video_name
      extended_features/<group>        only in files from older releases

The version attributes mean different things:

- ``format_version`` is the version of this layout: :data:`FORMAT_VERSION` in
  every file written now. A file without it predates the attribute and is read
  as format 1. A reader refuses a file whose format version is newer than its
  own :data:`FORMAT_VERSION`.
- ``feature_version`` holds ``FEATURE_VERSION``: the feature version of the JABS
  release that computed the features. JABS refuses to train from a file whose
  feature version differs from its own ``FEATURE_VERSION``.
- ``file_version`` is deprecated. It holds the same value as ``feature_version``
  (it is **not** the version of the file or its format, despite its name), and
  is the only place files from older releases record the feature version. It is
  still written because those releases read the feature version only from it.

Files from older releases may record ``min_pose_version`` instead of
``pose_capabilities``, an integer ``classifier_type``, or a top-level
``distance_unit``; the readers accept all three.
"""

import json
import logging
from collections.abc import Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt

from jabs.core.enums import ClassifierMode, ClassifierType, PoseCapability, ProjectDistanceUnit

logger = logging.getLogger(__name__)

# Version of the layout this module writes, stored in the FORMAT_VERSION_ATTR
# attribute. Bump it only for a change an older reader would misread or fail on
# (removing, renaming or retyping an attribute or dataset). An added attribute or
# dataset needs no bump, because older readers ignore it. Releases from before
# this attribute existed never check it, so a bump protects only later releases.
FORMAT_VERSION = 1
FORMAT_VERSION_ATTR = "format_version"

# HDF5 attribute holding FEATURE_VERSION, the feature version the features were
# computed with.
FEATURE_VERSION_ATTR = "feature_version"

# Deprecated HDF5 attribute holding the same value as FEATURE_VERSION_ATTR.
# Despite its name it is NOT the file or format version (that is
# FORMAT_VERSION_ATTR). Files from releases before FEATURE_VERSION_ATTR existed
# record the feature version only here, and those releases read it only from
# here, so it is still written. Removing it is a FORMAT_VERSION bump.
LEGACY_FEATURE_VERSION_ATTR = "file_version"

# HDF5 attribute set on a settings dataset whose value was JSON-encoded because
# it has no direct HDF5 equivalent. read_project_settings reads this attribute
# to decode the value back into the original Python object.
JSON_ENCODED_SETTING_ATTR = "json_encoded"

# Value stored in a group_mapping ``identity`` dataset when the cross-validation
# group is not tied to a single animal identity (VIDEO and FILENAME_PATTERN
# grouping). HDF5 has no null for an integer dataset, so the group mapping's
# ``identity`` of None is written as this sentinel and decoded back into None
# when read.
NO_IDENTITY_SENTINEL = -1

# HDF5 attribute holding the pose capabilities the exported features were computed
# with, as sorted string values. Older exports recorded a ``min_pose_version``
# attribute instead, which the readers map to capabilities.
POSE_CAPABILITIES_ATTR = "pose_capabilities"

# minimum legacy pose version that implied each capability, for exports written
# before training files recorded pose capabilities
_LEGACY_POSE_VERSION_CAPABILITIES: tuple[tuple[int, PoseCapability], ...] = (
    (3, PoseCapability.SOCIAL),
    (6, PoseCapability.SEGMENTATION),
    (8, PoseCapability.BOUNDING_BOXES),
)


class TrainingFileFormatError(ValueError):
    """A training data file is in a newer format than this reader supports."""


def _write_pose_capabilities(out_h5: h5py.File, capabilities: AbstractSet[PoseCapability]) -> None:
    """Store the pose capabilities as a sorted array of their string values.

    An explicit string dtype keeps an empty set an empty string array rather than
    the float array h5py would make of an empty list.

    Args:
        out_h5: Open HDF5 file to write into.
        capabilities: Pose capabilities the exported features were computed with.
    """
    out_h5.attrs.create(
        POSE_CAPABILITIES_ATTR,
        data=sorted(PoseCapability(c).value for c in capabilities),
        dtype=h5py.string_dtype(),
    )


@contextmanager
def _delete_on_failure(path: Path) -> Iterator[h5py.File]:
    """Open ``path`` for writing, deleting the partial file if writing fails.

    The file is overwritten in place, so an existing file keeps its owner, group,
    permissions and links, and one that cannot be opened for writing (such as a
    read-only file) is refused and left as it was. If writing fails after the
    file is opened, the partial file is deleted rather than left behind as a
    corrupt export; its earlier contents are lost either way. Through a symlink,
    the file it points to is the one written and deleted.

    Args:
        path: File to write.

    Yields:
        The open file to write into.
    """
    out_h5 = h5py.File(path, "w")
    try:
        with out_h5:
            yield out_h5
    except BaseException:
        Path(path).resolve().unlink(missing_ok=True)
        raise


def _write_common_attributes(
    out_h5: h5py.File,
    capabilities: AbstractSet[PoseCapability],
    classifier_type: ClassifierType,
    training_seed: int,
    feature_version: int,
    app_version: str,
    label_provenance: str | None = None,
) -> None:
    """Write the attributes every training file carries, binary or multi-class.

    The mode-specific attributes (``behavior`` for a binary file,
    ``classifier_mode`` for a multi-class one) are written by the writer itself.

    Args:
        out_h5: Open HDF5 file to write into.
        capabilities: Pose capabilities the exported features were computed with.
        classifier_type: The classifier type the data is exported for.
        training_seed: Random seed that makes the training split reproducible.
        feature_version: ``FEATURE_VERSION`` the features were computed with,
            stored in the ``feature_version`` attribute and the deprecated
            ``file_version`` one.
        app_version: Version of the application writing the file.
        label_provenance: Which labels were exported, as ``LabelProvenance`` JSON, or
            None if unknown.
    """
    out_h5.attrs[FORMAT_VERSION_ATTR] = FORMAT_VERSION
    if label_provenance is not None:
        out_h5.attrs["label_provenance"] = label_provenance
    out_h5.attrs[FEATURE_VERSION_ATTR] = feature_version
    out_h5.attrs[LEGACY_FEATURE_VERSION_ATTR] = feature_version
    out_h5.attrs["app_version"] = app_version
    _write_pose_capabilities(out_h5, capabilities)
    out_h5.attrs["classifier_type"] = classifier_type.value
    out_h5.attrs["training_seed"] = training_seed


def _read_label_provenance(in_h5: h5py.File) -> str | None:
    """Return a training file's label provenance JSON, or None for a file without it."""
    value = in_h5.attrs.get("label_provenance")
    if value is None:
        return None
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _write_features(
    out_h5: h5py.File,
    per_frame: Mapping[str, npt.ArrayLike],
    window: Mapping[str, npt.ArrayLike],
) -> None:
    """Write the per-frame and window feature matrices into the ``features`` group.

    Both file kinds lay the feature matrices out identically - one dataset per
    feature under ``features/per_frame`` and ``features/window`` - which is what
    lets either file be read with one decoder.

    Args:
        out_h5: Open HDF5 file to write into.
        per_frame: Per-frame feature name to its column of values.
        window: Window feature name to its column of values.
    """
    feature_group = out_h5.create_group("features")
    for kind, columns in (("per_frame", per_frame), ("window", window)):
        for feature, data in columns.items():
            feature_group.create_dataset(f"{kind}/{feature}", data=data)


def _write_group_mapping(
    out_h5: h5py.File, group_mapping: Mapping[int, Mapping[str, Any]]
) -> None:
    """Write the cross-validation group mapping into the training file.

    For each group, stores an ``identity`` (the animal identity, or
    ``NO_IDENTITY_SENTINEL`` when the group is not identity-specific) and a
    ``video_name``. ``identity`` is the sentinel for ``VIDEO`` and
    ``FILENAME_PATTERN`` grouping. For ``FILENAME_PATTERN`` groups, ``video_name``
    holds the regex-extracted group label (e.g. ``"cage_1234"``) rather than a
    single filename, since one group can span multiple videos.

    Args:
        out_h5: Open HDF5 file to write into.
        group_mapping: Mapping of group id to its source descriptor, with
            ``identity``, ``video`` and, for ``FILENAME_PATTERN`` groups, ``label``.
    """
    string_type = h5py.special_dtype(vlen=str)
    for group, info in group_mapping.items():
        identity_dset = out_h5.create_dataset(
            f"group_mapping/{group}/identity", (1,), dtype=np.int64
        )
        identity = info["identity"]
        identity_dset[:] = identity if identity is not None else NO_IDENTITY_SENTINEL
        video_name_dset = out_h5.create_dataset(
            f"group_mapping/{group}/video_name", (1,), dtype=string_type
        )
        video_name_dset[:] = info["label"] if info.get("label") is not None else info["video"]


def write_project_settings(
    h5_file: h5py.File | h5py.Group, settings: Mapping[str, Any], node: str = "settings"
) -> None:
    """Write project settings to a training file recursively.

    Lists (e.g. postprocessing stage configs), strings and None have no exact HDF5
    equivalent, so they are stored as a JSON string tagged with the
    ``JSON_ENCODED_SETTING_ATTR`` attribute. :func:`read_project_settings` uses that tag
    to decode the value back. Numbers and booleans are stored as they are.

    Settings may nest at most one level deep, which is as deep as
    :func:`read_project_settings` reads.

    Args:
        h5_file: Open HDF5 file or group to write to.
        settings: Project settings.
        node: Name of the group to write them into.

    Raises:
        ValueError: If a setting nests more than one level deep.
        TypeError: If a setting is neither a number nor a JSON-serializable value.
    """
    current_group = h5_file.require_group(node)
    for key, val in settings.items():
        if isinstance(val, Mapping):
            if any(isinstance(v, Mapping) for v in val.values()):
                raise ValueError(
                    f"setting '{key}' nests more than one level deep, "
                    "but training files store settings at most one level deep"
                )
            write_project_settings(current_group, val, key)
        elif isinstance(val, bool | int | float | np.number | np.bool_ | np.ndarray):
            current_group.create_dataset(key, data=val)
        else:
            dataset = current_group.create_dataset(key, data=json.dumps(val))
            dataset.attrs[JSON_ENCODED_SETTING_ATTR] = True


def write_training_data(
    path: Path,
    *,
    behavior: str,
    per_frame: Mapping[str, npt.ArrayLike],
    window: Mapping[str, npt.ArrayLike],
    labels: npt.ArrayLike,
    groups: npt.ArrayLike,
    group_mapping: Mapping[int, Mapping[str, Any]],
    settings: Mapping[str, Any],
    capabilities: AbstractSet[PoseCapability],
    classifier_type: ClassifierType,
    training_seed: int,
    feature_version: int,
    app_version: str,
    label_provenance: str | None = None,
) -> None:
    """Write a binary training data file, replacing any file at ``path``.

    If writing fails partway, the partial file is deleted, so no corrupt file is
    left at ``path``. A file that cannot be opened for writing is left as it was.

    Args:
        path: File to write.
        behavior: Name of the behavior the labels are for.
        per_frame: Per-frame feature name to its column of values, one per row.
        window: Window feature name to its column of values, one per row.
        labels: Label of each row.
        groups: Cross-validation group id of each row.
        group_mapping: Group id to its source descriptor; see
            :func:`read_training_data` for how it reads back.
        settings: The behavior's project settings.
        capabilities: Pose capabilities the features were computed with.
        classifier_type: The classifier type the data is exported for.
        training_seed: Random seed that makes the training split reproducible.
        feature_version: Feature version the features were computed with.
        app_version: Version of the application writing the file.
        label_provenance: Which labels were exported (``LabelProvenance`` JSON).

    Raises:
        OSError: If the file cannot be created or written.
    """
    logger.debug("Writing binary training data for %s to %s", behavior, path)
    with _delete_on_failure(path) as out_h5:
        _write_common_attributes(
            out_h5,
            capabilities,
            classifier_type,
            training_seed,
            feature_version,
            app_version,
            label_provenance,
        )
        out_h5.attrs["behavior"] = behavior
        write_project_settings(out_h5, settings, "settings")
        _write_features(out_h5, per_frame, window)

        out_h5.create_dataset("group", data=groups)
        out_h5.create_dataset("label", data=labels)

        # store the video/identity to group mapping in the h5 file
        _write_group_mapping(out_h5, group_mapping)


def write_multiclass_training_data(
    path: Path,
    *,
    class_names: Sequence[str],
    per_frame: Mapping[str, npt.ArrayLike],
    window: Mapping[str, npt.ArrayLike],
    labels_by_behavior: Mapping[str, npt.ArrayLike],
    groups: npt.ArrayLike,
    group_mapping: Mapping[int, Mapping[str, Any]],
    settings: Mapping[str, Any],
    capabilities: AbstractSet[PoseCapability],
    classifier_type: ClassifierType,
    training_seed: int,
    feature_version: int,
    app_version: str,
    label_provenance: str | None = None,
) -> None:
    """Write a multi-class training data file, replacing any file at ``path``.

    If writing fails partway, the partial file is deleted, so no corrupt file is
    left at ``path``. A file that cannot be opened for writing is left as it was.

    Label arrays are stored by class index (``labels/<i>``), so class names are
    never used as HDF5 paths.

    Args:
        path: File to write.
        class_names: Every class name, in class-index order.
        per_frame: Per-frame feature name to its column of values, one per row.
        window: Window feature name to its column of values, one per row.
        labels_by_behavior: Each name in ``class_names`` to its labels, one per row.
        groups: Cross-validation group id of each row.
        group_mapping: Group id to its source descriptor; see
            :func:`read_training_data` for how it reads back.
        settings: The project's settings.
        capabilities: Pose capabilities the features were computed with.
        classifier_type: The classifier type the data is exported for.
        training_seed: Random seed that makes the training split reproducible.
        feature_version: Feature version the features were computed with.
        app_version: Version of the application writing the file.
        label_provenance: Which labels were exported (``LabelProvenance`` JSON).

    Raises:
        OSError: If the file cannot be created or written.
    """
    logger.debug("Writing multi-class training data to %s", path)
    string_type = h5py.special_dtype(vlen=str)
    with _delete_on_failure(path) as out_h5:
        _write_common_attributes(
            out_h5,
            capabilities,
            classifier_type,
            training_seed,
            feature_version,
            app_version,
            label_provenance,
        )
        out_h5.attrs["classifier_mode"] = ClassifierMode.MULTICLASS.value

        # Full ordered class list: class_names[i] is the name for class index i.
        names_ds = out_h5.create_dataset(
            "class_names", shape=(len(class_names),), dtype=string_type
        )
        for i, name in enumerate(class_names):
            names_ds[i] = name

        write_project_settings(out_h5, settings, "settings")

        _write_features(out_h5, per_frame, window)

        labels_group = out_h5.create_group("labels")
        for i, name in enumerate(class_names):
            labels_group.create_dataset(str(i), data=labels_by_behavior[name])

        out_h5.create_dataset("group", data=groups)

        _write_group_mapping(out_h5, group_mapping)


def _decode_h5_string(value: Any) -> str:
    """Decode a value read from a variable-length string dataset.

    h5py returns variable-length strings as ``bytes``, which is not what the
    training-file readers document (and would render as ``b'video.avi'`` in a
    cross-validation report), so decode them to ``str``.

    Args:
        value: Value read from a variable-length string dataset.

    Returns:
        The value as a ``str``.
    """
    return value.decode() if isinstance(value, bytes) else str(value)


def _capabilities_for_legacy_pose_version(pose_version: int) -> frozenset[PoseCapability]:
    """Map the minimum pose version an older export recorded to pose capabilities.

    Args:
        pose_version: The ``min_pose_version`` attribute of an older export.

    Returns:
        ``SOCIAL`` from version 3, ``SEGMENTATION`` from 6 and ``BOUNDING_BOXES``
        from 8.
    """
    return frozenset(
        capability
        for min_version, capability in _LEGACY_POSE_VERSION_CAPABILITIES
        if pose_version >= min_version
    )


def _read_pose_capabilities(in_h5: h5py.File) -> frozenset[PoseCapability]:
    """Read the pose capabilities a training file's features were computed with.

    Exports record them as the ``pose_capabilities`` attribute. Exports written
    before that record a ``min_pose_version`` instead, which is mapped with
    :func:`_capabilities_for_legacy_pose_version`.

    Args:
        in_h5: Open training HDF5 file.

    Returns:
        The pose capabilities.
    """
    if POSE_CAPABILITIES_ATTR in in_h5.attrs:
        return frozenset(
            PoseCapability(_decode_h5_string(value))
            for value in in_h5.attrs[POSE_CAPABILITIES_ATTR]
        )
    return _capabilities_for_legacy_pose_version(int(in_h5.attrs["min_pose_version"]))


def _check_format_version(in_h5: h5py.File) -> None:
    """Refuse a training file written in a newer format than this reader knows.

    A file without a ``format_version`` attribute predates it and is format 1.
    The error message leaves out the file's path; callers add it.

    Args:
        in_h5: Open training HDF5 file.

    Raises:
        TrainingFileFormatError: If the file's format version is newer than
            :data:`FORMAT_VERSION`, or is not an integer.
    """
    stored = in_h5.attrs.get(FORMAT_VERSION_ATTR, 1)
    try:
        version = int(stored)
    except (TypeError, ValueError) as e:
        raise TrainingFileFormatError(
            f"The file records training file format {stored!r}, which this JABS does not "
            f"recognize. Upgrade JABS to read it."
        ) from e
    if version > FORMAT_VERSION:
        raise TrainingFileFormatError(
            f"The file uses training file format {version}, but this JABS reads "
            f"formats up to {FORMAT_VERSION}. Upgrade JABS to read it."
        )


def _read_feature_version(in_h5: h5py.File) -> int | None:
    """Read the ``FEATURE_VERSION`` a training file's features were computed with.

    It is stored in the ``feature_version`` attribute. Files from older releases
    record it only in the deprecated ``file_version`` attribute, which is read
    when ``feature_version`` is missing.

    Args:
        in_h5: Open training HDF5 file.

    Returns:
        The exporting release's ``FEATURE_VERSION``, or None when the file does
        not record one.
    """
    version = in_h5.attrs.get(FEATURE_VERSION_ATTR, in_h5.attrs.get(LEGACY_FEATURE_VERSION_ATTR))
    return None if version is None else int(version)


def _read_group_mapping(in_h5: h5py.File) -> dict[int, dict[str, Any]]:
    """Read the cross-validation group mapping from a training file.

    Both the binary and multi-class readers use this so the mapping is decoded the
    same way regardless of which writer wrote it: :func:`_write_group_mapping`
    stores the identity of a group that is not identity-specific as
    ``NO_IDENTITY_SENTINEL``, which is decoded back into ``None`` here.

    Args:
        in_h5: Open training HDF5 file.

    Returns:
        Mapping of group id to ``{"identity": int | None, "video": str}``. For
        ``FILENAME_PATTERN`` grouping, ``video`` holds the regex-extracted group
        label rather than a single video filename.
    """
    group_mapping: dict[int, dict[str, Any]] = {}
    # a file exported with no labeled rows has no group_mapping group
    for name, val in in_h5.get("group_mapping", {}).items():
        identity = int(val["identity"][0])
        group_mapping[int(name)] = {
            "identity": None if identity == NO_IDENTITY_SENTINEL else identity,
            "video": _decode_h5_string(val["video_name"][0]),
        }
    return group_mapping


def _read_feature_columns(
    in_h5: h5py.File,
) -> tuple[dict[str, npt.NDArray[np.generic]], dict[str, npt.NDArray[np.generic]]]:
    """Read the per-frame and window feature matrices from a training file.

    Both the binary and multi-class readers use this so the matrices are decoded
    the same way regardless of which writer wrote it: :func:`_write_features`
    lays them out identically in either file.

    Args:
        in_h5: Open training HDF5 file.

    Returns:
        Tuple of ``(per_frame, window)``, each mapping a feature name to its
        column, in the order the file lists the features.
    """

    def _columns(kind: str) -> dict[str, npt.NDArray[np.generic]]:
        """Read the ``features/<kind>`` group as feature name to column."""
        # a file exported with no labeled rows has no per_frame or window group
        group = in_h5.get(f"features/{kind}", {})
        return {name: dataset[:] for name, dataset in group.items()}

    return _columns("per_frame"), _columns("window")


def _read_setting_value(node: h5py.Dataset) -> Any:
    """Read the value of a single project settings dataset.

    Values that have no direct HDF5 equivalent (currently lists, such as the
    postprocessing stage configs) are written as JSON strings tagged with the
    ``JSON_ENCODED_SETTING_ATTR`` attribute, so decode those back into the original
    object. Settings written before that attribute existed are returned as stored.

    Args:
        node: settings dataset to read.

    Returns:
        The setting value, JSON-decoded when the dataset is tagged as JSON-encoded.

    Raises:
        ValueError: If a dataset tagged as JSON-encoded does not hold valid JSON.
    """
    value = node[...].item()
    if node.attrs.get(JSON_ENCODED_SETTING_ATTR, False):
        try:
            return json.loads(value)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"setting '{node.name}' is tagged as JSON-encoded but could not be decoded: {e}"
            ) from e
    return value


def read_project_settings(h5_file: h5py.Group) -> dict[str, Any]:
    """Read the project settings stored in a training file.

    Args:
        h5_file: Open HDF5 group holding the settings, as written by
            :func:`write_project_settings`.

    Returns:
        The project settings, with sub-groups read back as nested dicts.
    """
    all_settings: dict[str, Any] = {}
    root_len = len(h5_file.name) + 1

    def _walk_project_settings(name: str, node: h5py.Group | h5py.Dataset) -> None:
        """Add one settings node to ``all_settings``; a callback for h5py's ``visititems``.

        ``visititems`` ignores the callback's return value (a non-None one stops the
        walk), so this mutates the enclosing ``all_settings`` dict instead. Settings
        nest at most one level deep.

        Args:
            name: Path of the node relative to the settings group.
            node: The group or dataset being visited.
        """
        fullname = node.name[root_len:]
        if isinstance(node, h5py.Group):
            # an empty sub-group has no datasets to visit, so record it here
            all_settings.setdefault(fullname, {})
        elif isinstance(node, h5py.Dataset):
            if "/" in fullname:
                level_name, key = fullname.split("/")
                level_settings = all_settings.get(level_name, {})
                level_settings.update({key: _read_setting_value(node)})
                all_settings.update({level_name: level_settings})
            else:
                all_settings.update({fullname: _read_setting_value(node)})

    h5_file.visititems(_walk_project_settings)
    return all_settings


def _read_distance_unit(in_h5: h5py.File, settings: dict) -> ProjectDistanceUnit:
    """Determine which distance unit a training file's features were computed in.

    :func:`write_training_data` does not write a top-level ``distance_unit``
    attribute; the unit it records is the behavior's ``cm_units`` setting, which
    :func:`write_project_settings` stores inside the file's ``settings`` group.
    Reading only the attribute therefore reported ``PIXEL`` for every file the
    current writer writes, including exports of cm-unit projects.

    The attribute is still honored when present, so a training file written by an
    older JABS release that did store it keeps reading back as it used to.

    Args:
        in_h5: Open training HDF5 file.
        settings: Project settings already read from the file, as returned by
            :func:`read_project_settings`.

    Returns:
        ``ProjectDistanceUnit.CM`` when the features were computed in cm,
        ``ProjectDistanceUnit.PIXEL`` otherwise.
    """
    unit = in_h5.attrs.get("distance_unit")
    if unit is not None:
        return ProjectDistanceUnit[unit]
    # cm_units is a bool, but files exported by older releases may hold a
    # ProjectDistanceUnit (PIXEL == 0, CM == 1) from the project defaults; both
    # read as truthy for cm
    return ProjectDistanceUnit.CM if settings.get("cm_units") else ProjectDistanceUnit.PIXEL


def read_training_data(training_file: Path) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Read a binary training data file.

    Args:
        training_file: Path to a binary training file, as written by
            :func:`write_training_data`.

    Returns:
        Tuple of ``(features, group_mapping)`` where ``features`` contains:
            - ``behavior``: name of the behavior the data was exported for
            - ``labels``: ndarray of integer labels, one per feature row
            - ``groups``: ndarray of group IDs, aligned to the feature rows
            - ``per_frame``: per-frame feature name to its column
            - ``window``: window feature name to its column
            - ``classifier_type``: ClassifierType enum
            - ``distance_unit``: ProjectDistanceUnit enum, taken from the
              exported ``cm_units`` setting (see :func:`_read_distance_unit`)
            - ``training_seed``: int
            - ``settings``: dict of project settings
            - ``pose_capabilities``: frozenset of PoseCapability the features were
              computed with (mapped from ``min_pose_version`` for older exports)
            - ``feature_version``: int ``FEATURE_VERSION`` the features were
              computed with (the file's ``feature_version`` attribute, or the
              deprecated ``file_version`` one in older files), or None when the
              file does not record one
            - ``extended_features``: feature group name to its list of feature
              names, read from the file's ``extended_features`` group. ``None``
              when the file has no such group, which is the case for every file
              :func:`write_training_data` writes.

        ``group_mapping`` maps group ID → ``{"identity": int | None, "video": str}``.
        ``identity`` is None for a group that is not tied to a single animal
        identity (``VIDEO`` and ``FILENAME_PATTERN`` grouping), in which case
        ``video`` is the video filename or the regex-extracted group label
        respectively.

    Raises:
        TrainingFileFormatError: If the file is in a newer format than
            :data:`FORMAT_VERSION`.
        ValueError: If the file records a classifier type that is not recognized.
    """
    logger.debug("Reading binary training data from %s", training_file)
    features: dict[str, Any] = {}

    with h5py.File(training_file, "r") as in_h5:
        _check_format_version(in_h5)
        features["pose_capabilities"] = _read_pose_capabilities(in_h5)
        features["feature_version"] = _read_feature_version(in_h5)
        features["behavior"] = in_h5.attrs["behavior"]
        features["settings"] = read_project_settings(in_h5["settings"])
        features["training_seed"] = int(in_h5.attrs["training_seed"])
        features["label_provenance"] = _read_label_provenance(in_h5)

        # Handle classifier_type - support both old integer format and new string format
        classifier_type_value = in_h5.attrs["classifier_type"]
        if isinstance(classifier_type_value, (int, np.integer)):  # noqa: UP038
            # Old integer format: 1 = Random Forest, 3 = XGBoost
            if classifier_type_value == 1:
                features["classifier_type"] = ClassifierType.RANDOM_FOREST
            elif classifier_type_value == 3:
                features["classifier_type"] = ClassifierType.XGBOOST
            else:
                raise ValueError(f"Unknown classifier type integer: {classifier_type_value}")
        else:
            # New string format: "Random Forest" or "XGBoost"
            features["classifier_type"] = ClassifierType(classifier_type_value)
        features["distance_unit"] = _read_distance_unit(in_h5, features["settings"])

        features["labels"] = in_h5["label"][:]
        features["groups"] = in_h5["group"][:]

        features["per_frame"], features["window"] = _read_feature_columns(in_h5)

        # extract the group mapping from h5 file
        group_mapping = _read_group_mapping(in_h5)

        # load required extended features
        if "extended_features" in in_h5:
            features["extended_features"] = {}
            for group in in_h5["extended_features"]:
                features["extended_features"][group] = []
                for f in in_h5[f"extended_features/{group}"]:
                    features["extended_features"][group].append(f.decode("utf-8"))
        else:
            features["extended_features"] = None

    return features, group_mapping


def read_multiclass_training_data(
    training_file: Path,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Read a multi-class training data file.

    Args:
        training_file: Path to a multi-class training file, as written by
            :func:`write_multiclass_training_data`.

    Returns:
        Tuple of ``(features, group_mapping)`` where ``features`` contains:
            - ``class_names``: ordered list of all class names (index 0 = ``MULTICLASS_NONE_BEHAVIOR``)
            - ``behavior_names``: behavior names only (class_names[1:])
            - ``labels_by_behavior``: dict mapping each class name to its label array
            - ``per_frame``: per-frame feature name to its column
            - ``window``: window feature name to its column
            - ``groups``: ndarray of group IDs
            - ``classifier_type``: ClassifierType enum
            - ``training_seed``: int
            - ``settings``: dict of project settings
            - ``pose_capabilities``: frozenset of PoseCapability the features were
              computed with (mapped from ``min_pose_version`` for older exports)
            - ``feature_version``: int ``FEATURE_VERSION`` the features were
              computed with (the file's ``feature_version`` attribute, or the
              deprecated ``file_version`` one in older files), or None when the
              file does not record one

        ``group_mapping`` maps group ID → ``{"identity": int | None, "video": str}``.

    Raises:
        TrainingFileFormatError: If the file is in a newer format than
            :data:`FORMAT_VERSION`.
        ValueError: If the file does not contain a multi-class training export.
    """
    logger.debug("Reading multi-class training data from %s", training_file)
    features: dict[str, Any] = {}

    with h5py.File(training_file, "r") as in_h5:
        _check_format_version(in_h5)
        classifier_mode = in_h5.attrs.get("classifier_mode", "")
        if classifier_mode != "multiclass":
            raise ValueError(
                f"{training_file} is not a multi-class training file "
                f"(classifier_mode={classifier_mode!r})."
            )

        features["pose_capabilities"] = _read_pose_capabilities(in_h5)
        features["feature_version"] = _read_feature_version(in_h5)
        features["training_seed"] = int(in_h5.attrs["training_seed"])
        features["label_provenance"] = _read_label_provenance(in_h5)
        features["classifier_type"] = ClassifierType(in_h5.attrs["classifier_type"])
        features["settings"] = read_project_settings(in_h5["settings"])

        class_names = [_decode_h5_string(n) for n in in_h5["class_names"][:]]
        features["class_names"] = class_names
        features["behavior_names"] = class_names[1:]

        labels_by_behavior: dict[str, npt.NDArray[np.generic]] = {}
        for i, name in enumerate(class_names):
            labels_by_behavior[name] = in_h5[f"labels/{i}"][:]
        features["labels_by_behavior"] = labels_by_behavior

        features["groups"] = in_h5["group"][:]

        features["per_frame"], features["window"] = _read_feature_columns(in_h5)

        group_mapping = _read_group_mapping(in_h5)

    return features, group_mapping
