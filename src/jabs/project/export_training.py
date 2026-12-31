"""Export a JABS project's labeled features as a training data file.

The file's layout belongs to :mod:`jabs.io.training_data`; these exporters
collect the features, labels and settings from the project and write them.
"""

import logging
from collections.abc import Set as AbstractSet
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

import jabs.feature_extraction
import jabs.version
from jabs.core.constants import FINAL_TRAIN_SEED, MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import PoseCapability
from jabs.io.training_data import write_multiclass_training_data, write_training_data
from jabs.project.project_utils import to_safe_name

# these are used for type hints, but cause circular imports
# TYPE_CHECKING is always false at runtime, so this gets around that
# also requires enclosing Project and Classifier type hints in quotes
if TYPE_CHECKING:
    import pandas as pd

    from jabs.core.enums import ClassifierType
    from jabs.project import Project

logger = logging.getLogger(__name__)


def _feature_columns(frame: "pd.DataFrame") -> dict[str, npt.NDArray[np.generic]]:
    """Return a feature matrix as a mapping of feature name to its column.

    Raises:
        ValueError: If the matrix has duplicate column names, which a mapping would
            silently collapse to the last one.
    """
    if not frame.columns.is_unique:
        duplicates = sorted(set(frame.columns[frame.columns.duplicated()]))
        raise ValueError(f"duplicate feature column names: {duplicates}")
    return {name: np.asarray(column) for name, column in frame.items()}


def _without_excluded_rows(
    features: dict[str, Any], group_mapping: dict[int, dict[str, Any]]
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Return the labeled features and group mapping without the rows excluded from training.

    The project collects the rows of excluded videos so cross-validation can hold them
    out, and leaves dropping them to whoever trains on the features. A training file is
    only ever trained on, so they are dropped here, using the same row selection as the
    final fit in the GUI and ``jabs-cli cross-validation``.

    Args:
        features: Feature payload from ``Project.get_*labeled_features``.
        group_mapping: Mapping of group id to its source, from the same call.

    Returns:
        Tuple of ``(features, group_mapping)``; the inputs when nothing is excluded.
        Groups left without any rows are dropped from the mapping.

    Raises:
        ValueError: If every labeled row is excluded.
    """
    # Imported here rather than at module scope because jabs.classifier
    # imports jabs.project, so a top-level import would be circular.
    from jabs.classifier import included_row_mask

    mask = included_row_mask(features)
    if mask is None:
        return features, group_mapping
    if not mask.any():
        raise ValueError(
            "No labeled frames to export: every labeled video is excluded from training."
        )

    logger.info(
        "Leaving %d of %d labeled frames out of the export: their videos are excluded "
        "from training",
        np.count_nonzero(~mask),
        len(mask),
    )
    included = {
        **features,
        **{key: features[key][mask] for key in ("per_frame", "window", "groups")},
    }
    if "labels" in features:
        included["labels"] = features["labels"][mask]
    if "labels_by_behavior" in features:
        included["labels_by_behavior"] = {
            name: labels[mask] for name, labels in features["labels_by_behavior"].items()
        }
    # every remaining row is included
    included["excluded_rows"] = np.zeros(int(mask.sum()), dtype=bool)
    remaining = set(included["groups"].tolist())
    return included, {gid: info for gid, info in group_mapping.items() if gid in remaining}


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
    file can be used for retraining classifiers outside the current environment. Videos
    excluded from training are left out.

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
        ValueError: If every labeled video is excluded from training.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    features, group_mapping = _without_excluded_rows(*project.get_labeled_features(behavior))

    if out_file is None:
        out_file = project.dir / f"{to_safe_name(behavior)}_training_{ts}.h5"

    write_training_data(
        out_file,
        behavior=behavior,
        per_frame=_feature_columns(features["per_frame"]),
        window=_feature_columns(features["window"]),
        labels=features["labels"],
        groups=features["groups"],
        group_mapping=group_mapping,
        settings=project.settings_manager.get_behavior(behavior),
        capabilities=capabilities,
        classifier_type=classifier_type,
        training_seed=training_seed,
        feature_version=jabs.feature_extraction.FEATURE_VERSION,
        app_version=jabs.version.version_str(),
        label_provenance=features.get("label_provenance"),
    )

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
    outside the current environment with a stable class-index mapping. Videos excluded
    from training are left out.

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
        ValueError: If every labeled video is excluded from training.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    features, group_mapping = _without_excluded_rows(*project.get_multiclass_labeled_features())

    if out_file is None:
        out_file = project.dir / f"multiclass_training_{ts}.h5"

    behavior_names = project.settings_manager.behavior_names
    # class_names[0] is always MULTICLASS_NONE_BEHAVIOR; behavior_names[i] maps to class i+1.
    class_names = [MULTICLASS_NONE_BEHAVIOR, *behavior_names]

    write_multiclass_training_data(
        out_file,
        class_names=class_names,
        per_frame=_feature_columns(features["per_frame"]),
        window=_feature_columns(features["window"]),
        labels_by_behavior=features["labels_by_behavior"],
        groups=features["groups"],
        group_mapping=group_mapping,
        settings=project.get_project_defaults(),
        capabilities=capabilities,
        classifier_type=classifier_type,
        training_seed=training_seed,
        feature_version=jabs.feature_extraction.FEATURE_VERSION,
        app_version=jabs.version.version_str(),
        label_provenance=features.get("label_provenance"),
    )

    return out_file
