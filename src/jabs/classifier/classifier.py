"""Binary behavior classifier (behavior vs. not-behavior)."""

import copy
import logging
import warnings
from pathlib import Path
from typing import ClassVar

import numpy as np
import numpy.typing as npt
import pandas as pd

from jabs.core.enums import (
    DEFAULT_CV_GROUPING_STRATEGY,
    ClassifierType,
    CrossValidationGroupingStrategy,
    compile_grouping_regex,
    filename_group_key,
)
from jabs.io.trained_classifier import TrainingSummary
from jabs.project import Project, load_training_data

from . import classifier_utils
from .base import BaseClassifier

logger = logging.getLogger(__name__)


class Classifier(BaseClassifier):
    """A binary behavior classifier (behavior vs. not-behavior).

    Supports training, evaluating, saving, and loading classifiers for
    behavioral data using Random Forest, HistGradientBoosting, CatBoost,
    XGBoost, or LightGBM algorithms. Persistence and identity machinery are
    inherited from :class:`BaseClassifier`.

    Attributes:
        LABEL_THRESHOLD: Minimum number of labels required per group.
    """

    LABEL_THRESHOLD: ClassVar[int] = classifier_utils.LABEL_THRESHOLD

    _VERSION: ClassVar[int] = 11
    _MULTICLASS: ClassVar[bool] = False
    _PERSISTED_REQUIRED: ClassVar[tuple[str, ...]] = (
        "_classifier",
        "_behavior",
        "_project_settings",
        "_classifier_type",
        "_feature_names",
        "_feature_version",
    )

    def __init__(
        self,
        classifier: ClassifierType = ClassifierType.RANDOM_FOREST,
        n_jobs: int = 1,
    ) -> None:
        super().__init__(classifier_type=classifier, n_jobs=n_jobs)
        self._behavior: str | None = None

    @classmethod
    def from_training_file(
        cls, path: Path, classifier_type: ClassifierType | None = None, n_jobs: int = -1
    ) -> "Classifier":
        """Initialize a classifier from an exported training data file.

        This method loads the training data and trains a classifier.

        Args:
            path: exported training data file
            classifier_type: Override the classifier algorithm stored in the training
                file. If ``None``, the type recorded in the file is used.
            n_jobs: Number of CPU threads to train with; -1 uses all available cores.

        Returns:
            trained Classifier object
        """
        loaded_training_data, group_mapping = load_training_data(path)
        behavior = loaded_training_data["behavior"]

        classifier = cls(n_jobs=n_jobs)
        classifier.behavior_name = behavior
        classifier.set_dict_settings(loaded_training_data["settings"])
        classifier._apply_training_file_classifier_type(
            ClassifierType(loaded_training_data["classifier_type"]), classifier_type
        )
        training_features = classifier.combine_data(
            loaded_training_data["per_frame"], loaded_training_data["window"]
        )
        classifier.train(
            {
                "training_data": training_features,
                "training_labels": loaded_training_data["labels"],
                "feature_version": loaded_training_data["feature_version"],
                "label_provenance": loaded_training_data.get("label_provenance"),
            },
            random_seed=loaded_training_data["training_seed"],
        )

        classifier._record_training_file(path, loaded_training_data["groups"], group_mapping)

        return classifier

    @property
    def behavior_name(self) -> str | None:
        """Return the behavior name property."""
        return self._behavior

    @behavior_name.setter
    def behavior_name(self, value: str | None) -> None:
        """Set the behavior name property."""
        self._behavior = value

    def _saved_behavior_names(self) -> list[str]:
        """Return the behavior name, or nothing if it was never set."""
        return [] if self._behavior is None else [self._behavior]

    @classmethod
    def _new_from_saved(
        cls, behavior_names: list[str], classifier_type: ClassifierType
    ) -> "Classifier":
        """Return an untrained classifier for a saved behavior name."""
        classifier = cls(classifier_type)
        classifier.behavior_name = behavior_names[0] if behavior_names else None
        return classifier

    @staticmethod
    def get_leave_one_group_out_max(
        labels: np.ndarray,
        groups: np.ndarray,
        excluded_rows: npt.NDArray[np.bool_] | None = None,
    ) -> int:
        """Count the number of possible leave-one-group-out splits.

        Args:
            labels: Labels to check against the per-class threshold.
            groups: Group id corresponding to each label.
            excluded_rows: Mask of the rows held out of training (eligible for the
                test group, but never part of a training fold).

        Returns:
            Number of groups that can serve as a valid test split.

        Note: labels excludes label for frames with no identity.
        """
        return classifier_utils.count_valid_logo_splits(
            labels,
            groups,
            label_threshold=Classifier.LABEL_THRESHOLD,
            excluded_rows=excluded_rows,
        )

    @staticmethod
    def leave_one_group_out(
        per_frame_features: pd.DataFrame,
        window_features: pd.DataFrame,
        labels: np.ndarray,
        groups: np.ndarray,
        excluded_rows: npt.NDArray[np.bool_] | None = None,
    ):
        """Yield "leave one group out" train/test splits.

        Args:
            per_frame_features: per frame features for all labeled data
            window_features: window features for all labeled data
            labels: labels corresponding to each feature row
            groups: group id corresponding to each feature row
            excluded_rows: mask of the rows held out of training (eligible for the
                test group, but never part of a training fold)

        Yields:
            Dict with training_data, training_labels, training_idx, test_data,
            test_labels, test_idx, test_group, and feature_names. See
            :func:`jabs.classifier.classifier_utils.leave_one_group_out` for what
            the index arrays contain.
        """
        yield from classifier_utils.leave_one_group_out(
            per_frame_features,
            window_features,
            labels,
            groups,
            label_threshold=Classifier.LABEL_THRESHOLD,
            excluded_rows=excluded_rows,
        )

    @staticmethod
    def downsample_balance(
        features: pd.DataFrame, labels: np.ndarray, random_seed: int | None = None
    ):
        """Downsample features and labels to an equal class distribution."""
        return classifier_utils.downsample_balance(features, labels, random_seed)

    @staticmethod
    def augment_symmetric(
        features: pd.DataFrame, labels: np.ndarray, random_str: str = "ASygRQDZJD"
    ):
        """Augment features with left/right reflected duplicates."""
        return classifier_utils.augment_symmetric(features, labels, random_str)

    def set_project_settings(self, project: Project, behavior: str | None = None) -> None:
        """Assign a copy of the project settings to the classifier.

        It is a deep copy, because the project changes its settings in place: the
        classifier has to keep the ones it is trained with.

        Args:
            project: Project to copy classifier-relevant settings from.
            behavior: Behavior to scope settings to. Defaults to this
                classifier's current ``behavior_name`` when not given. When no
                behavior can be resolved, project-level defaults are used
                instead of behavior-scoped settings. Passing ``behavior``
                explicitly avoids the historical requirement to set
                ``behavior_name`` before calling this method.
        """
        effective_behavior = behavior if behavior is not None else self._behavior
        if effective_behavior is None:
            self._project_settings = project.get_project_defaults()
        else:
            self._project_settings = copy.deepcopy(
                project.settings_manager.get_behavior(effective_behavior)
            )

    def train(self, data: dict, random_seed: int | None = None) -> None:
        """Train the classifier.

        Args:
            data: dict returned from train_test_split(). Data loaded from an
                exported training file also carries its ``feature_version``: the
                ``FEATURE_VERSION`` it was exported with. An optional
                ``label_provenance`` (``LabelProvenance`` JSON) is recorded with the
                classifier.
            random_seed: optional random seed for reproducibility.

        Raises:
            ClassifierFeatureVersionError: If ``data`` was exported with another
                feature version.
            ValueError: If project settings are unset.
        """
        if self._project_settings is None:
            raise ValueError("Project settings for classifier unset, cannot train classifier.")
        feature_version = self._training_feature_version(data)

        if "feature_names" in data:
            self._feature_names = data["feature_names"]
        else:
            self._feature_names = data["training_data"].columns.to_list()

        # fit in feature_names order: prediction selects the columns in that order
        features = data["training_data"][self._feature_names]
        labels = data["training_labels"]
        labeled_frames = np.bincount(labels, minlength=2).tolist()
        # Symmetric augmentation should occur before balancing so that the
        # class with more labels can sample from the whole set.
        if self._project_settings.get("symmetric_behavior", False):
            features, labels = self.augment_symmetric(features, labels)
        if self._project_settings.get("balance_labels", False):
            features, labels = self.downsample_balance(features, labels, random_seed)

        classifier = self._create_classifier(random_seed=random_seed)
        cleaned_features = self._clean_features(features)
        with warnings.catch_warnings(), self._openmp_thread_limit():
            warnings.simplefilter("ignore", category=FutureWarning)
            self._classifier = self._fit_estimator(classifier, cleaned_features, labels)

        self._feature_version = feature_version
        self._training = TrainingSummary(
            seed=random_seed,
            labeled_frames=labeled_frames,
            label_provenance=data.get("label_provenance"),
        )
        self.reset_persistence_identity()

    def predict(
        self, features: pd.DataFrame, frame_indexes: np.ndarray | None = None
    ) -> np.ndarray:
        """Predict classes for a given set of features.

        Args:
            features: DataFrame of feature data to classify.
            frame_indexes: Frame indexes to classify (default all).

        Returns:
            Predicted class vector. Frames absent from ``frame_indexes`` are
            assigned -1.
        """
        cleaned_features = self._get_features_to_classify(self._clean_features(features))
        with warnings.catch_warnings(), self._openmp_thread_limit():
            warnings.simplefilter("ignore", category=FutureWarning)
            result = self._classifier.predict(
                self._estimator_input(cleaned_features), **self._predict_kwargs()
            )

        if frame_indexes is not None:
            result_adjusted = np.full(result.shape, -1, dtype=np.int8)
            result_adjusted[frame_indexes] = result[frame_indexes]
            result = result_adjusted

        return result

    def predict_proba(
        self, features: pd.DataFrame, frame_indexes: np.ndarray | None = None
    ) -> np.ndarray:
        """Predict probabilities for a given set of features.

        Args:
            features: DataFrame of feature data to classify.
            frame_indexes: Frame indexes to classify (default all).

        Returns:
            Prediction probability matrix. Frames absent from ``frame_indexes``
            are assigned zero probabilities.
        """
        cleaned_features = self._get_features_to_classify(self._clean_features(features))
        with warnings.catch_warnings(), self._openmp_thread_limit():
            warnings.simplefilter("ignore", category=FutureWarning)
            result = self._classifier.predict_proba(
                self._estimator_input(cleaned_features), **self._predict_kwargs()
            )

        if frame_indexes is not None:
            result_adjusted = np.full(result.shape, 0, dtype=np.float32)
            result_adjusted[frame_indexes] = result[frame_indexes]
            result = result_adjusted

        return result

    def print_feature_importance(self, limit: int = 20) -> None:
        """Print the most important features and their importance.

        Args:
            limit: Maximum number of features to print.
        """
        feature_importance = self.get_feature_importance(limit=limit)
        if not feature_importance:
            logger.info(
                "Feature importances are not available for %s.",
                self._classifier_type.value,
            )
            return
        print(f"{'Feature Name':100} Importance")
        print("-" * 120)
        for feature, importance in feature_importance[:limit]:
            print(f"{feature:100} {importance:0.2f}")

    @staticmethod
    def accuracy_score(truth: np.ndarray, predictions: np.ndarray) -> float:
        """Return accuracy score."""
        return classifier_utils.accuracy_score(truth, predictions)

    @staticmethod
    def precision_recall_score(truth: np.ndarray, predictions: np.ndarray):
        """Return precision/recall/f-score/support."""
        return classifier_utils.precision_recall_score(truth, predictions)

    @staticmethod
    def confusion_matrix(truth: np.ndarray, predictions: np.ndarray) -> np.ndarray:
        """Return the confusion matrix."""
        return classifier_utils.confusion_matrix(truth, predictions)

    @staticmethod
    def count_label_threshold(
        all_counts: dict,
        cv_grouping_strategy: CrossValidationGroupingStrategy = DEFAULT_CV_GROUPING_STRATEGY,
        cv_grouping_regex: str | None = None,
    ) -> int:
        """Count groups that meet the label-threshold criteria.

        Args:
            all_counts: Labeled frame and bout counts for the entire project.
                Structure is a dict[video_name][identity] of fragmented and
                unfragmented frame/bout count tuples.
            cv_grouping_strategy: Cross-validation grouping strategy.
            cv_grouping_regex: Regex used to extract a grouping key from each video
                filename when ``cv_grouping_strategy`` is ``FILENAME_PATTERN``. An
                empty or invalid regex yields a count of 0 (no trainable groups).

        Returns:
            Number of groups that meet the labeling threshold criteria.

        Note:
            Uses "fragmented" label counts since these reflect labels usable
            for training.
        """
        group_count = 0
        if cv_grouping_strategy == CrossValidationGroupingStrategy.INDIVIDUAL:
            for video in all_counts:
                for identity_count in all_counts[video].values():
                    if (
                        identity_count["fragmented_frame_counts"][0] >= Classifier.LABEL_THRESHOLD
                        and identity_count["fragmented_frame_counts"][1]
                        >= Classifier.LABEL_THRESHOLD
                    ):
                        group_count += 1
        elif cv_grouping_strategy == CrossValidationGroupingStrategy.VIDEO:
            for video in all_counts:
                behavior_sum = 0
                not_behavior_sum = 0
                for identity_count in all_counts[video].values():
                    behavior_sum += identity_count["fragmented_frame_counts"][0]
                    not_behavior_sum += identity_count["fragmented_frame_counts"][1]
                if (
                    behavior_sum >= Classifier.LABEL_THRESHOLD
                    and not_behavior_sum >= Classifier.LABEL_THRESHOLD
                ):
                    group_count += 1
        elif cv_grouping_strategy == CrossValidationGroupingStrategy.FILENAME_PATTERN:
            try:
                pattern = compile_grouping_regex(cv_grouping_regex or "")
            except ValueError:
                return 0
            group_sums: dict[str, list[int]] = {}
            for video in all_counts:
                label = filename_group_key(video, pattern)
                sums = group_sums.setdefault(label, [0, 0])
                for identity_count in all_counts[video].values():
                    sums[0] += identity_count["fragmented_frame_counts"][0]
                    sums[1] += identity_count["fragmented_frame_counts"][1]
            for behavior_sum, not_behavior_sum in group_sums.values():
                if (
                    behavior_sum >= Classifier.LABEL_THRESHOLD
                    and not_behavior_sum >= Classifier.LABEL_THRESHOLD
                ):
                    group_count += 1
        else:
            raise ValueError(f"Unknown cv_grouping_strategy: {cv_grouping_strategy}")
        return group_count

    @staticmethod
    def _label_totals(all_counts: dict) -> tuple[int, int]:
        """Sum behavior and not-behavior labeled frames over every video and identity.

        Args:
            all_counts: Labeled frame and bout counts for the entire project.

        Returns:
            Tuple of (behavior frames, not-behavior frames), using the
            "fragmented" counts that reflect labels usable for training.
        """
        behavior_total = 0
        not_behavior_total = 0
        for video_counts in all_counts.values():
            for identity_counts in video_counts.values():
                behavior_total += identity_counts["fragmented_frame_counts"][0]
                not_behavior_total += identity_counts["fragmented_frame_counts"][1]
        return behavior_total, not_behavior_total

    @staticmethod
    def label_threshold_met(
        all_counts: dict,
        min_groups: int,
        cv_grouping_strategy: CrossValidationGroupingStrategy = DEFAULT_CV_GROUPING_STRATEGY,
        cv_grouping_regex: str | None = None,
    ) -> bool:
        """Determine whether the labeling threshold is met.

        Args:
            all_counts: Labeled frame and bout counts for the entire project.
            min_groups: Number of cross-validation iterations requested. Zero (or
                less) means cross-validation is disabled, in which case grouping
                does not matter and only the project-wide label totals are checked.
            cv_grouping_strategy: Cross-validation grouping strategy.
            cv_grouping_regex: Regex used for ``FILENAME_PATTERN`` grouping (see
                :meth:`count_label_threshold`).

        Returns:
            True if there are enough groups meeting the threshold, or, when
            cross-validation is disabled, if both classes have at least
            ``LABEL_THRESHOLD`` labeled frames across the project.
        """
        if min_groups <= 0:
            # Feature collection assigns group ids whatever k is, so an unusable
            # FILENAME_PATTERN regex still fails the run - keep gating on it here
            # rather than letting training raise.
            if cv_grouping_strategy == CrossValidationGroupingStrategy.FILENAME_PATTERN:
                try:
                    compile_grouping_regex(cv_grouping_regex or "")
                except ValueError:
                    return False
            # No cross-validation requested, so there is no test split to hold out
            # and grouping does not matter: the final fit uses every labeled row,
            # wherever the labels came from.
            behavior_total, not_behavior_total = Classifier._label_totals(all_counts)
            return (
                behavior_total >= Classifier.LABEL_THRESHOLD
                and not_behavior_total >= Classifier.LABEL_THRESHOLD
            )
        group_count = Classifier.count_label_threshold(
            all_counts,
            cv_grouping_strategy=cv_grouping_strategy,
            cv_grouping_regex=cv_grouping_regex,
        )
        # "Leave one group out" needs a test group plus at least one training
        # group, so k iterations require max(2, k) groups.
        return group_count >= max(2, min_groups)
