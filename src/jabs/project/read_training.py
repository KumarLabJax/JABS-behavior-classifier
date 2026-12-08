import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from jabs.core.enums import ClassifierType, PoseCapability, ProjectDistanceUnit

from .export_training import (
    JSON_ENCODED_SETTING_ATTR,
    NO_IDENTITY_SENTINEL,
    POSE_CAPABILITIES_ATTR,
)

# minimum legacy pose version that implied each capability, for exports written
# before training files recorded pose capabilities
_LEGACY_POSE_VERSION_CAPABILITIES: tuple[tuple[int, PoseCapability], ...] = (
    (3, PoseCapability.SOCIAL),
    (6, PoseCapability.SEGMENTATION),
    (8, PoseCapability.BOUNDING_BOXES),
)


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


def _read_file_version(in_h5: h5py.File) -> int | None:
    """Read the feature version a training file was exported with.

    Args:
        in_h5: Open training HDF5 file.

    Returns:
        The file's ``file_version`` (the exporting release's ``FEATURE_VERSION``),
        or None when the file does not record one.
    """
    version = in_h5.attrs.get("file_version")
    return None if version is None else int(version)


def _read_group_mapping(in_h5: h5py.File) -> dict[int, dict[str, Any]]:
    """Read the cross-validation group mapping from a training file.

    Both the binary and multi-class readers use this so the mapping is decoded the
    same way regardless of which export wrote it:
    :func:`jabs.project.export_training._write_group_mapping` stores the identity of
    a group that is not identity-specific as ``NO_IDENTITY_SENTINEL``, which is
    decoded back into ``None`` here.

    Args:
        in_h5: Open training HDF5 file.

    Returns:
        Mapping of group id to ``{"identity": int | None, "video": str}``. For
        ``FILENAME_PATTERN`` grouping, ``video`` holds the regex-extracted group
        label rather than a single video filename.
    """
    group_mapping: dict[int, dict[str, Any]] = {}
    for name, val in in_h5["group_mapping"].items():
        identity = int(val["identity"][0])
        group_mapping[int(name)] = {
            "identity": None if identity == NO_IDENTITY_SENTINEL else identity,
            "video": _decode_h5_string(val["video_name"][0]),
        }
    return group_mapping


def _read_feature_frames(in_h5: h5py.File) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the per-frame and window feature matrices from a training file.

    Both the binary and multi-class readers use this so the matrices are decoded
    the same way regardless of which export wrote it:
    :func:`jabs.project.export_training._write_features` lays them out identically
    in either file.

    Args:
        in_h5: Open training HDF5 file.

    Returns:
        Tuple of ``(per_frame, window)`` DataFrames, one column per feature.
    """

    def _frame(kind: str) -> pd.DataFrame:
        return pd.DataFrame(
            {name: dataset[:] for name, dataset in in_h5[f"features/{kind}"].items()}
        )

    return _frame("per_frame"), _frame("window")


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


def read_project_settings(h5_file: h5py.Group) -> dict:
    """read dict of project settings

    Args:
        h5_file: open h5 file to read settings from

    Returns:
        dictionary of all project settings
    """
    all_settings = {}
    root_len = len(h5_file.name) + 1

    def _walk_project_settings(name, node) -> None:
        """read dict of project settings walker

        Args:
            name: root where node is located
            node: name of node currently visiting

        meant to be used with h5py's visititems
        this walk can't use return/yield, so we mutate the enclosing
        ``all_settings`` dict on each visit instead of returning anything
        settings can only be a max of 1 deep
        """
        fullname = node.name[root_len:]
        if isinstance(node, h5py.Dataset):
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

    ``export_training_data()`` does not write a top-level ``distance_unit``
    attribute; the unit it exports is the behavior's ``cm_units`` setting, which
    ``write_project_settings()`` stores inside the file's ``settings`` group.
    Reading only the attribute therefore reported ``PIXEL`` for every file the
    current exporter writes, including exports of cm-unit projects.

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


def load_training_data(training_file: Path) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Load binary training data from an exported HDF5 file.

    Args:
        training_file: Path to a binary training HDF5 file produced by
            ``export_training_data()``.

    Returns:
        Tuple of ``(features, group_mapping)`` where ``features`` contains:
            - ``behavior``: name of the behavior the data was exported for
            - ``labels``: ndarray of integer labels, one per feature row
            - ``groups``: ndarray of group IDs, aligned to the feature rows
            - ``per_frame``: DataFrame of per-frame features
            - ``window``: DataFrame of window features
            - ``classifier_type``: ClassifierType enum
            - ``distance_unit``: ProjectDistanceUnit enum, taken from the
              exported ``cm_units`` setting (see :func:`_read_distance_unit`)
            - ``training_seed``: int
            - ``settings``: dict of project settings
            - ``pose_capabilities``: frozenset of PoseCapability the features were
              computed with (mapped from ``min_pose_version`` for older exports)
            - ``file_version``: int feature version the file was exported with, or
              None when the file does not record one
            - ``extended_features``: feature group name to its list of feature
              names, read from the file's ``extended_features`` group. ``None``
              when the file has no such group, which is the case for every file
              the current ``export_training_data()`` writes.

        ``group_mapping`` maps group ID → ``{"identity": int | None, "video": str}``.
        ``identity`` is None for a group that is not tied to a single animal
        identity (``VIDEO`` and ``FILENAME_PATTERN`` grouping), in which case
        ``video`` is the video filename or the regex-extracted group label
        respectively.

    Raises:
        ValueError: If the file records a classifier type that is not recognized.
    """
    features: dict[str, Any] = {}

    with h5py.File(training_file, "r") as in_h5:
        features["pose_capabilities"] = _read_pose_capabilities(in_h5)
        features["file_version"] = _read_file_version(in_h5)
        features["behavior"] = in_h5.attrs["behavior"]
        features["settings"] = read_project_settings(in_h5["settings"])
        features["training_seed"] = in_h5.attrs["training_seed"]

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

        features["per_frame"], features["window"] = _read_feature_frames(in_h5)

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


def load_multiclass_training_data(
    training_file: Path,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Load multi-class training data from an exported HDF5 file.

    Args:
        training_file: Path to a multi-class training HDF5 file produced by
            ``export_training_data_multiclass()``.

    Returns:
        Tuple of ``(features, group_mapping)`` where ``features`` contains:
            - ``class_names``: ordered list of all class names (index 0 = ``MULTICLASS_NONE_BEHAVIOR``)
            - ``behavior_names``: behavior names only (class_names[1:])
            - ``labels_by_behavior``: dict mapping each class name to its label array
            - ``per_frame``: DataFrame of per-frame features
            - ``window``: DataFrame of window features
            - ``groups``: ndarray of group IDs
            - ``classifier_type``: ClassifierType enum
            - ``training_seed``: int
            - ``settings``: dict of project settings
            - ``pose_capabilities``: frozenset of PoseCapability the features were
              computed with (mapped from ``min_pose_version`` for older exports)
            - ``file_version``: int feature version the file was exported with, or
              None when the file does not record one

        ``group_mapping`` maps group ID → ``{"identity": int | None, "video": str}``.

    Raises:
        ValueError: If the file does not contain a multi-class training export.
    """
    features: dict[str, Any] = {}

    with h5py.File(training_file, "r") as in_h5:
        classifier_mode = in_h5.attrs.get("classifier_mode", "")
        if classifier_mode != "multiclass":
            raise ValueError(
                f"{training_file} is not a multi-class training file "
                f"(classifier_mode={classifier_mode!r})."
            )

        features["pose_capabilities"] = _read_pose_capabilities(in_h5)
        features["file_version"] = _read_file_version(in_h5)
        features["training_seed"] = in_h5.attrs["training_seed"]
        features["classifier_type"] = ClassifierType(in_h5.attrs["classifier_type"])
        features["settings"] = read_project_settings(in_h5["settings"])

        class_names = [_decode_h5_string(n) for n in in_h5["class_names"][:]]
        features["class_names"] = class_names
        features["behavior_names"] = class_names[1:]

        labels_by_behavior: dict[str, np.ndarray] = {}
        for i, name in enumerate(class_names):
            labels_by_behavior[name] = in_h5[f"labels/{i}"][:]
        features["labels_by_behavior"] = labels_by_behavior

        features["groups"] = in_h5["group"][:]

        features["per_frame"], features["window"] = _read_feature_frames(in_h5)

        group_mapping = _read_group_mapping(in_h5)

    return features, group_mapping
