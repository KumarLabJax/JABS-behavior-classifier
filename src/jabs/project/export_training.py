import json
from collections.abc import Set as AbstractSet
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

import jabs.feature_extraction
import jabs.version
from jabs.core.constants import FINAL_TRAIN_SEED, MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierMode, PoseCapability
from jabs.project.project_utils import to_safe_name

# these are used for type hints, but cause circular imports
# TYPE_CHECKING is always false at runtime, so this gets around that
# also requires enclosing Project and Classifier type hints in quotes
if TYPE_CHECKING:
    from jabs.core.enums import ClassifierType
    from jabs.project import Project


# HDF5 attribute set on a settings dataset whose value was JSON-encoded because
# it has no direct HDF5 equivalent. jabs.project.read_training reads this
# attribute to decode the value back into the original Python object.
JSON_ENCODED_SETTING_ATTR = "json_encoded"

# Value stored in a group_mapping ``identity`` dataset when the cross-validation
# group is not tied to a single animal identity (VIDEO and FILENAME_PATTERN
# grouping). HDF5 has no null for an integer dataset, so the group mapping's
# ``identity`` of None is written as this sentinel and
# jabs.project.read_training decodes it back into None.
NO_IDENTITY_SENTINEL = -1

# HDF5 attribute holding the pose capabilities the exported features were computed
# with, as sorted string values. Older exports recorded a ``min_pose_version``
# attribute instead; jabs.project.read_training maps it to capabilities.
POSE_CAPABILITIES_ATTR = "pose_capabilities"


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


def _write_common_attributes(
    out_h5: h5py.File,
    capabilities: AbstractSet[PoseCapability],
    classifier_type: "ClassifierType",
    training_seed: int,
) -> None:
    """Write the attributes every training export carries, binary or multi-class.

    The mode-specific attributes (``behavior`` for a binary export,
    ``classifier_mode`` for a multi-class one) are written by the exporter itself.

    Args:
        out_h5: Open HDF5 file to write into.
        capabilities: Pose capabilities the exported features were computed with.
        classifier_type: The classifier type the data is exported for.
        training_seed: Random seed that makes the training split reproducible.
    """
    out_h5.attrs["file_version"] = jabs.feature_extraction.FEATURE_VERSION
    out_h5.attrs["app_version"] = jabs.version.version_str()
    _write_pose_capabilities(out_h5, capabilities)
    out_h5.attrs["classifier_type"] = classifier_type.value
    out_h5.attrs["training_seed"] = training_seed


def _write_features(out_h5: h5py.File, features: dict) -> None:
    """Write the per-frame and window feature matrices into the ``features`` group.

    Both exports lay the feature matrices out identically -- one dataset per
    feature under ``features/per_frame`` and ``features/window`` -- which is what
    lets :func:`jabs.project.read_training` read either file with one decoder.

    Args:
        out_h5: Open HDF5 file to write into.
        features: Labeled feature data, whose ``per_frame`` and ``window`` entries
            map a feature name to its column of values.
    """
    feature_group = out_h5.create_group("features")
    for kind in ("per_frame", "window"):
        for feature, data in features[kind].items():
            feature_group.create_dataset(f"{kind}/{feature}", data=data)


def _write_group_mapping(
    out_h5: h5py.File, group_mapping: dict[int, dict], string_type: np.dtype
) -> None:
    """Write the cross-validation group mapping into the exported HDF5 file.

    For each group, stores an ``identity`` (the animal identity, or
    ``NO_IDENTITY_SENTINEL`` when the group is not identity-specific) and a
    ``video_name``. ``identity`` is the sentinel for ``VIDEO`` and
    ``FILENAME_PATTERN`` grouping. For ``FILENAME_PATTERN`` groups, ``video_name``
    holds the regex-extracted group label (e.g. ``"cage_1234"``) rather than a
    single filename, since one group can span multiple videos.

    Args:
        out_h5: Open HDF5 file to write into.
        group_mapping: Mapping of group id to its source descriptor.
        string_type: h5py variable-length string dtype for the video_name dataset.
    """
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


def export_training_data(
    project: "Project",
    behavior: str,
    capabilities: AbstractSet[PoseCapability],
    classifier_type: "ClassifierType",
    training_seed: int = FINAL_TRAIN_SEED,
    out_file: Path | None = None,
):
    """
    Export labeled training data from a JABS project for classifier retraining.

    This function extracts features and labels for a specified behavior and writes them,
    along with relevant project and classifier metadata, to an HDF5 file. The exported
    file can be used for retraining classifiers outside the current environment.

    Args:
        project (Project): The JABS project to export data from.
        behavior (str): Name of the behavior to export.
        capabilities (AbstractSet[PoseCapability]): Pose capabilities the project's
            features were computed with (the project's capability intersection).
        classifier_type (ClassifierType): The classifier type for which data is exported.
        training_seed (int): Random seed to ensure reproducible training splits.
        out_file (Path, optional): Output file path. If None, a file is created in the
            project directory with a timestamped name.

    Returns:
        Path: The path to the exported HDF5 file.

    Raises:
        OSError: If the output file cannot be created or written.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    features, group_mapping = project.get_labeled_features(behavior)

    if out_file is None:
        out_file = project.dir / f"{to_safe_name(behavior)}_training_{ts}.h5"

    string_type = h5py.special_dtype(vlen=str)

    with h5py.File(out_file, "w") as out_h5:
        _write_common_attributes(out_h5, capabilities, classifier_type, training_seed)
        out_h5.attrs["behavior"] = behavior
        write_project_settings(out_h5, project.settings_manager.get_behavior(behavior), "settings")
        _write_features(out_h5, features)

        out_h5.create_dataset("group", data=features["groups"])
        out_h5.create_dataset("label", data=features["labels"])

        # store the video/identity to group mapping in the h5 file
        _write_group_mapping(out_h5, group_mapping, string_type)

    # return output path, so if it was generated automatically the caller
    # will know
    return out_file


def export_training_data_multiclass(
    project: "Project",
    capabilities: AbstractSet[PoseCapability],
    classifier_type: "ClassifierType",
    training_seed: int = FINAL_TRAIN_SEED,
    out_file: Path | None = None,
) -> Path:
    """Export labeled training data from a JABS multi-class project for classifier retraining.

    Collects per-frame and window features alongside per-behavior label arrays and writes
    them to an HDF5 file. The exported file can be used to retrain a ``MultiClassClassifier``
    outside the current environment with a stable class-index mapping.

    Args:
        project: The JABS project to export data from.
        capabilities: Pose capabilities the project's features were computed with
            (the project's capability intersection).
        classifier_type: The classifier type for which data is exported.
        training_seed: Random seed to ensure reproducible training splits.
        out_file: Output file path. If None, a file is created in the project directory
            with a timestamped name.

    Returns:
        Path: The path to the exported HDF5 file.

    Raises:
        OSError: If the output file cannot be created or written.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    features, group_mapping = project.get_multiclass_labeled_features()

    if out_file is None:
        out_file = project.dir / f"multiclass_training_{ts}.h5"

    string_type = h5py.special_dtype(vlen=str)
    behavior_names = project.settings_manager.behavior_names
    # class_names[0] is always MULTICLASS_NONE_BEHAVIOR; behavior_names[i] maps to class i+1.
    class_names = [MULTICLASS_NONE_BEHAVIOR, *behavior_names]

    with h5py.File(out_file, "w") as out_h5:
        _write_common_attributes(out_h5, capabilities, classifier_type, training_seed)
        out_h5.attrs["classifier_mode"] = ClassifierMode.MULTICLASS.value

        # Full ordered class list: class_names[i] is the name for class index i.
        names_ds = out_h5.create_dataset(
            "class_names", shape=(len(class_names),), dtype=string_type
        )
        for i, name in enumerate(class_names):
            names_ds[i] = name

        write_project_settings(out_h5, project.get_project_defaults(), "settings")

        _write_features(out_h5, features)

        # Label arrays stored by class index so behavior names are never used as HDF5 paths.
        labels_group = out_h5.create_group("labels")
        for i, name in enumerate(class_names):
            labels_group.create_dataset(str(i), data=features["labels_by_behavior"][name])

        out_h5.create_dataset("group", data=features["groups"])

        _write_group_mapping(out_h5, group_mapping, string_type)

    return out_file


def write_project_settings(
    h5_file: h5py.File | h5py.Group, settings: dict, node: str = "settings"
):
    """write project settings to a training h5 file recursively

    Lists (e.g. postprocessing stage configs) have no direct HDF5 equivalent, so they
    are stored as a JSON string tagged with the ``JSON_ENCODED_SETTING_ATTR`` attribute.
    :func:`jabs.project.read_training.read_project_settings` uses that tag to decode the
    value back into a list.

    Args:
        h5_file: open h5 file to write to
        settings: dict of project settings
        node: name of the node to write to
    """
    current_group = h5_file.require_group(node)
    for key, val in settings.items():
        if type(val) is dict:
            write_project_settings(current_group, val, key)
        elif isinstance(val, list):
            dataset = current_group.create_dataset(key, data=json.dumps(val))
            dataset.attrs[JSON_ENCODED_SETTING_ATTR] = True
        else:
            current_group.create_dataset(key, data=val)
