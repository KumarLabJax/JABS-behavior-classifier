"""Tests for MultiClassClassifier."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from jabs.classifier import classifier_utils
from jabs.classifier.factories import CATBOOST_AVAILABLE
from jabs.classifier.multi_class_classifier import MultiClassClassifier
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierType, CrossValidationGroupingStrategy
from jabs.feature_extraction import FEATURE_VERSION
from jabs.project import TrackLabels

try:
    import xgboost  # noqa: F401

    _XGBOOST_AVAILABLE = True
except ImportError:
    _XGBOOST_AVAILABLE = False

# Shorthand for label enum values used throughout tests
_B = TrackLabels.Label.BEHAVIOR
_N = TrackLabels.Label.NOT_BEHAVIOR
_X = TrackLabels.Label.NONE

BEHAVIOR_NAMES = ["running", "grooming"]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def two_behavior_labels() -> dict[str, np.ndarray]:
    """Label arrays for two behaviors across 12 frames.

    Layout:
        Frames 0-2:  running  (class 1)
        Frames 3-5:  grooming (class 2)
        Frames 6-8:  "None" explicit background (class 0)
        Frames 9-11: unlabeled (NONE — excluded)
    """
    n = 12
    running = np.full(n, _X, dtype=np.int8)
    grooming = np.full(n, _X, dtype=np.int8)
    none_beh = np.full(n, _X, dtype=np.int8)

    running[0:3] = _B
    grooming[3:6] = _B
    none_beh[6:9] = _B

    return {
        "running": running,
        "grooming": grooming,
        MULTICLASS_NONE_BEHAVIOR: none_beh,
    }


@pytest.fixture
def synthetic_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    """12-row per-frame and window feature DataFrames."""
    rng = np.random.default_rng(0)
    per_frame = pd.DataFrame(
        {
            "feat_a": rng.standard_normal(12),
            "feat_b": rng.standard_normal(12),
        }
    )
    window = pd.DataFrame({"feat_c": rng.standard_normal(12)})
    return per_frame, window


@pytest.fixture
def trained_clf(two_behavior_labels, synthetic_features) -> MultiClassClassifier:
    """A MultiClassClassifier trained on the synthetic fixture data."""
    per_frame, window = synthetic_features
    clf = MultiClassClassifier(BEHAVIOR_NAMES)
    clf.train(
        {
            "per_frame": per_frame,
            "window": window,
            "labels_by_behavior": two_behavior_labels,
        },
        random_seed=42,
    )
    return clf


@pytest.fixture
def combined_features(synthetic_features) -> pd.DataFrame:
    """Combined per-frame + window feature DataFrame (as passed to predict)."""
    per_frame, window = synthetic_features
    return pd.concat([per_frame, window], axis=1)


# ---------------------------------------------------------------------------
# merge_labels — label merging logic
# ---------------------------------------------------------------------------


class TestMergeLabels:
    """Tests for classifier_utils.merge_labels (multi-class label merging)."""

    def test_behavior_frames_map_to_correct_class_index(self, two_behavior_labels):
        """Frames labeled BEHAVIOR for each behavior map to class 1 and 2."""
        labels, mask = classifier_utils.merge_labels(two_behavior_labels, BEHAVIOR_NAMES)

        # 9 frames included: 3 running (class 1) + 3 grooming (class 2) + 3 none (class 0)
        assert mask.sum() == 9
        assert np.count_nonzero(labels == 1) == 3  # running
        assert np.count_nonzero(labels == 2) == 3  # grooming
        assert np.count_nonzero(labels == 0) == 3  # background

    def test_none_label_frames_excluded(self, two_behavior_labels):
        """Frames with NONE label on all behaviors are excluded from training."""
        _, mask = classifier_utils.merge_labels(two_behavior_labels, BEHAVIOR_NAMES)

        # frames 9-11 are unlabeled → excluded
        assert not mask[9]
        assert not mask[10]
        assert not mask[11]

    def test_not_behavior_frames_excluded(self):
        """NOT_BEHAVIOR frames (without a matching "None" BEHAVIOR label) are excluded."""
        labels_by_behavior = {
            "walking": np.array([_B, _B, _N, _N, _X, _X], dtype=np.int8),
        }
        _, mask = classifier_utils.merge_labels(labels_by_behavior, ["walking"])

        # only the first two BEHAVIOR frames are included
        assert mask.sum() == 2
        assert mask[0] and mask[1]
        assert not mask[2] and not mask[3]

    def test_none_behavior_maps_to_class_zero(self):
        """BEHAVIOR in MULTICLASS_NONE_BEHAVIOR TrackLabels maps to class 0."""
        labels_by_behavior = {
            "walking": np.array([_B, _B, _X, _X], dtype=np.int8),
            MULTICLASS_NONE_BEHAVIOR: np.array([_X, _X, _B, _B], dtype=np.int8),
        }
        labels, mask = classifier_utils.merge_labels(labels_by_behavior, ["walking"])

        assert mask.sum() == 4
        np.testing.assert_array_equal(labels, [1, 1, 0, 0])

    def test_behavior_ordering_respected(self):
        """Class indices follow the order of behavior_names (1-based)."""
        labels_by_behavior = {
            "c": np.array([_B, _X, _X, _X, _X, _X], dtype=np.int8),
            "a": np.array([_X, _X, _B, _X, _X, _X], dtype=np.int8),
            "b": np.array([_X, _X, _X, _X, _B, _X], dtype=np.int8),
        }
        behavior_names = ["a", "b", "c"]  # alphabetical, class 1/2/3
        labels, _ = classifier_utils.merge_labels(labels_by_behavior, behavior_names)

        # "a" → class 1, "b" → class 2, "c" → class 3; frames 0, 2 and 4 are the
        # labeled ones, so the classes appear in that frame order
        np.testing.assert_array_equal(labels, [3, 1, 2])

    def test_empty_labels_by_behavior_raises(self):
        """Empty labels_by_behavior raises ValueError."""
        with pytest.raises(ValueError, match="must not be empty"):
            classifier_utils.merge_labels({}, ["running"])

    def test_conflicting_behavior_labels_raises(self):
        """Frames with BEHAVIOR in more than one behavior raise ValueError."""
        labels_by_behavior = {
            "running": np.array([_B, _X, _X, _X], dtype=np.int8),
            "grooming": np.array([_B, _B, _X, _X], dtype=np.int8),
        }
        with pytest.raises(ValueError, match="Conflicting BEHAVIOR labels"):
            classifier_utils.merge_labels(labels_by_behavior, ["running", "grooming"])

    def test_missing_behavior_in_dict_is_skipped(self):
        """Behavior names not present in labels_by_behavior are silently skipped."""
        labels_by_behavior = {
            "running": np.array([_B, _B, _X, _X], dtype=np.int8),
            # "grooming" intentionally absent
        }
        labels, mask = classifier_utils.merge_labels(labels_by_behavior, ["running", "grooming"])
        assert mask.sum() == 2
        np.testing.assert_array_equal(labels, [1, 1])


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


class TestMultiClassClassifierInit:
    """Tests for MultiClassClassifier.__init__."""

    def test_default_initialization(self) -> None:
        """A fresh classifier has the expected defaults and binary-compatible metadata."""
        clf = MultiClassClassifier(BEHAVIOR_NAMES)
        assert clf.classifier_type == ClassifierType.RANDOM_FOREST
        assert clf.behavior_names == BEHAVIOR_NAMES
        assert clf.feature_names is None
        # unsaved classifier exposes the same metadata defaults as the binary classifier
        assert clf.classifier_name == ClassifierType.RANDOM_FOREST.value
        assert clf.classifier_file is None
        assert clf.classifier_hash is None
        assert clf.project_settings == {}

    def test_behavior_names_stored_as_copy(self):
        """Mutating the input list does not affect the stored behavior names."""
        names = ["a", "b"]
        clf = MultiClassClassifier(names)
        names.append("c")
        assert clf.behavior_names == ["a", "b"]

    def test_hist_gradient_boosting_initialization(self):
        """HistGradientBoosting is accepted without optional extras in multi-class mode."""
        clf = MultiClassClassifier(BEHAVIOR_NAMES, ClassifierType.HIST_GRADIENT_BOOSTING)
        assert clf.classifier_type == ClassifierType.HIST_GRADIENT_BOOSTING
        assert clf.classifier_name == ClassifierType.HIST_GRADIENT_BOOSTING.value

    def test_invalid_classifier_type_raises(self):
        """Unsupported classifier type raises ValueError."""
        with (
            patch.object(
                MultiClassClassifier, "_supported_classifier_choices", return_value=set()
            ),
            pytest.raises(ValueError, match="Invalid classifier type"),
        ):
            MultiClassClassifier(BEHAVIOR_NAMES, ClassifierType.RANDOM_FOREST)

    def test_empty_behavior_names_raises(self):
        """Empty behavior_names raises ValueError."""
        with pytest.raises(ValueError, match="must not be empty"):
            MultiClassClassifier([])

    def test_reserved_none_behavior_name_raises(self):
        """Including MULTICLASS_NONE_BEHAVIOR in behavior_names raises ValueError."""
        with pytest.raises(ValueError, match="reserved name"):
            MultiClassClassifier(["running", MULTICLASS_NONE_BEHAVIOR])

    def test_duplicate_behavior_names_raises(self):
        """Duplicate entries in behavior_names raise ValueError."""
        with pytest.raises(ValueError, match="duplicate"):
            MultiClassClassifier(["running", "grooming", "running"])


# ---------------------------------------------------------------------------
# get_class_names
# ---------------------------------------------------------------------------


def test_get_class_names():
    """get_class_names returns background + behavior names in order."""
    clf = MultiClassClassifier(["walking", "rearing"])
    assert clf.get_class_names() == [MULTICLASS_NONE_BEHAVIOR, "walking", "rearing"]


# ---------------------------------------------------------------------------
# rename_behavior
# ---------------------------------------------------------------------------


class TestRenameBehavior:
    """Renaming a behavior preserves class-index order and validates inputs."""

    def test_rename_preserves_class_index(self):
        """Renaming keeps the behavior's position (and therefore class index)."""
        clf = MultiClassClassifier(["walking", "rearing", "grooming"])
        clf.rename_behavior("rearing", "standing")
        assert clf.behavior_names == ["walking", "standing", "grooming"]
        assert clf.get_class_names() == [
            MULTICLASS_NONE_BEHAVIOR,
            "walking",
            "standing",
            "grooming",
        ]

    def test_rename_unknown_behavior_raises(self):
        """Renaming a behavior not in the classifier raises ValueError."""
        clf = MultiClassClassifier(["walking", "rearing"])
        with pytest.raises(ValueError, match="not known"):
            clf.rename_behavior("missing", "standing")

    def test_rename_to_existing_behavior_raises(self):
        """Renaming to a name already present raises ValueError."""
        clf = MultiClassClassifier(["walking", "rearing"])
        with pytest.raises(ValueError, match="already exists"):
            clf.rename_behavior("walking", "rearing")

    def test_rename_to_reserved_name_raises(self):
        """Renaming to the reserved None name raises ValueError."""
        clf = MultiClassClassifier(["walking", "rearing"])
        with pytest.raises(ValueError, match="reserved"):
            clf.rename_behavior("walking", MULTICLASS_NONE_BEHAVIOR)


# ---------------------------------------------------------------------------
# Classifier compatibility surface
# ---------------------------------------------------------------------------


class TestClassifierCompatibility:
    """Tests for Classifier-compatible API used by GUI threads."""

    def test_set_dict_settings_copies(self):
        """set_dict_settings stores and returns a defensive copy."""
        clf = MultiClassClassifier(BEHAVIOR_NAMES)
        settings = {"window_size": 9, "balance_labels": True}
        clf.set_dict_settings(settings)
        settings["window_size"] = 99

        stored = clf.project_settings
        stored["balance_labels"] = False
        assert clf.project_settings["window_size"] == 9
        assert clf.project_settings["balance_labels"] is True

    @pytest.mark.skipif(not CATBOOST_AVAILABLE, reason="catboost not installed")
    def test_set_classifier(self):
        """set_classifier updates classifier_type for supported values."""
        clf = MultiClassClassifier(BEHAVIOR_NAMES)
        clf.set_classifier(ClassifierType.CATBOOST)
        assert clf.classifier_type == ClassifierType.CATBOOST

    def test_set_classifier_invalid_raises(self):
        """set_classifier raises for unsupported classifier types."""
        clf = MultiClassClassifier(BEHAVIOR_NAMES)
        with (
            patch.object(
                MultiClassClassifier,
                "_supported_classifier_choices",
                return_value={ClassifierType.RANDOM_FOREST},
            ),
            pytest.raises(ValueError, match="Invalid Classifier Type"),
        ):
            clf.set_classifier(ClassifierType.CATBOOST)

    def test_classifier_choices(self):
        """classifier_choices returns enum->name mapping for supported classifiers."""
        clf = MultiClassClassifier(BEHAVIOR_NAMES)
        choices = clf.classifier_choices()
        assert clf.classifier_type in choices
        assert choices[clf.classifier_type] == clf.classifier_type.value

    def test_combine_data(self, synthetic_features):
        """combine_data concatenates per-frame and window features."""
        per_frame, window = synthetic_features
        combined = MultiClassClassifier.combine_data(per_frame, window)
        assert list(combined.columns) == ["feat_a", "feat_b", "feat_c"]
        assert combined.shape[0] == per_frame.shape[0]

    def test_derive_predictions(self):
        """derive_predictions returns argmax class plus confidence and handles no-pose rows."""
        probabilities = np.array(
            [
                [0.1, 0.7, 0.2],
                [0.0, 0.0, 0.0],
                [0.6, 0.2, 0.2],
            ],
            dtype=np.float32,
        )
        predictions, confidence = MultiClassClassifier.derive_predictions(probabilities)
        np.testing.assert_array_equal(predictions, np.array([1, -1, 0], dtype=np.int8))
        np.testing.assert_allclose(confidence, np.array([0.7, 0.0, 0.6], dtype=np.float32))

    def test_get_feature_importance(self, trained_clf):
        """get_feature_importance returns ranked feature tuples after training."""
        top = trained_clf.get_feature_importance(limit=2)
        # three features were trained on, so ``limit`` is what trims the list to two
        assert len(top) == 2
        assert all(isinstance(name, str) and isinstance(score, float) for name, score in top)
        assert {name for name, _ in top} <= set(trained_clf.feature_names)
        # ranked, highest importance first
        scores = [score for _, score in top]
        assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------


class TestTrain:
    """Tests for MultiClassClassifier.train."""

    def test_train_sets_feature_names(self, trained_clf):
        """Training populates feature_names: per-frame columns, then window columns."""
        assert trained_clf.feature_names == ["feat_a", "feat_b", "feat_c"]

    def test_train_missing_key_raises(self, synthetic_features):
        """Missing required key in data raises ValueError."""
        per_frame, window = synthetic_features
        clf = MultiClassClassifier(BEHAVIOR_NAMES)
        with pytest.raises(ValueError, match="Missing required key"):
            clf.train({"per_frame": per_frame, "window": window})

    def test_train_with_balance_labels(self, synthetic_features):
        """Training with balance_labels downsamples every class to the smallest one."""
        per_frame, window = synthetic_features
        # 12 frames: 6 running, 2 grooming, 3 background; frame 11 is unlabeled
        running = np.full(12, _X, dtype=np.int8)
        grooming = np.full(12, _X, dtype=np.int8)
        none_beh = np.full(12, _X, dtype=np.int8)
        running[0:6] = _B
        grooming[6:8] = _B
        none_beh[8:11] = _B
        clf = MultiClassClassifier(BEHAVIOR_NAMES)

        with patch.object(
            RandomForestClassifier, "fit", autospec=True, side_effect=RandomForestClassifier.fit
        ) as fit_spy:
            clf.train(
                {
                    "per_frame": per_frame,
                    "window": window,
                    "labels_by_behavior": {
                        "running": running,
                        "grooming": grooming,
                        MULTICLASS_NONE_BEHAVIOR: none_beh,
                    },
                    "settings": {"balance_labels": True},
                },
                random_seed=42,
            )

        assert clf.feature_names is not None
        _, fit_features, fit_labels = fit_spy.call_args.args
        # each of the three classes is cut to the 2 frames of the smallest (grooming)
        assert len(fit_features) == 6
        assert np.bincount(fit_labels).tolist() == [2, 2, 2]

    def test_train_persists_effective_settings(self, two_behavior_labels, synthetic_features):
        """Training persists resolved settings for later classification reuse."""
        per_frame, window = synthetic_features
        clf = MultiClassClassifier(BEHAVIOR_NAMES)
        clf.train(
            {
                "per_frame": per_frame,
                "window": window,
                "labels_by_behavior": two_behavior_labels,
                "settings": {"window_size": 13, "balance_labels": True},
            },
            random_seed=42,
        )
        assert clf.project_settings["window_size"] == 13
        assert clf.project_settings["balance_labels"] is True

    @pytest.mark.parametrize(
        "classifier_type",
        [
            pytest.param(
                ClassifierType.CATBOOST,
                marks=pytest.mark.skipif(not CATBOOST_AVAILABLE, reason="catboost not installed"),
            ),
            pytest.param(
                ClassifierType.XGBOOST,
                marks=pytest.mark.skipif(not _XGBOOST_AVAILABLE, reason="xgboost not installed"),
            ),
        ],
    )
    def test_train_and_predict_alternate_classifier_types(
        self,
        classifier_type,
        two_behavior_labels,
        synthetic_features,
        combined_features,
    ):
        """Train and predict smoke test for non-default classifier types."""
        per_frame, window = synthetic_features
        clf = MultiClassClassifier(BEHAVIOR_NAMES, classifier_type)
        clf.train(
            {
                "per_frame": per_frame,
                "window": window,
                "labels_by_behavior": two_behavior_labels,
            },
            random_seed=42,
        )
        predictions = clf.predict(combined_features)
        assert predictions.shape == (len(combined_features),)
        if classifier_type == ClassifierType.XGBOOST:
            assert clf._classifier.get_booster().feature_names == clf.feature_names

    def test_train_with_symmetric_augmentation(self, two_behavior_labels):
        """Training with symmetric_behavior does not raise."""
        per_frame = pd.DataFrame(
            {
                "left_angle": np.random.default_rng(1).standard_normal(12),
                "right_angle": np.random.default_rng(2).standard_normal(12),
            }
        )
        window = pd.DataFrame({"w": np.zeros(12)})
        clf = MultiClassClassifier(BEHAVIOR_NAMES)

        with patch.object(
            RandomForestClassifier, "fit", autospec=True, side_effect=RandomForestClassifier.fit
        ) as fit_spy:
            clf.train(
                {
                    "per_frame": per_frame,
                    "window": window,
                    "labels_by_behavior": two_behavior_labels,
                    "settings": {"symmetric_behavior": True},
                },
                random_seed=42,
            )

        assert clf.feature_names is not None
        _, fit_features, fit_labels = fit_spy.call_args.args
        # 9 of the 12 frames are labeled; augmentation appends a reflected copy of each
        assert len(fit_features) == 18
        assert len(fit_labels) == 18


# ---------------------------------------------------------------------------
# predict / predict_proba
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_jobs_kwargs", "expected_n_jobs"),
    [({}, -1), ({"n_jobs": 2}, 2)],
    ids=["all-cores-by-default", "limited"],
)
def test_from_training_file_trains_with_n_jobs(
    tmp_path, two_behavior_labels, synthetic_features, n_jobs_kwargs, expected_n_jobs
) -> None:
    """A classifier trained from an exported file uses the requested thread count."""
    per_frame, window = synthetic_features
    loaded = {
        "behavior_names": BEHAVIOR_NAMES,
        "classifier_type": ClassifierType.RANDOM_FOREST,
        "settings": {},
        "per_frame": per_frame,
        "window": window,
        "labels_by_behavior": two_behavior_labels,
        "feature_version": FEATURE_VERSION,
        "training_seed": 42,
        "groups": np.zeros(len(per_frame), dtype=int),
    }
    with (
        patch(
            "jabs.classifier.multi_class_classifier.load_multiclass_training_data",
            return_value=(loaded, {0: {"identity": 0, "video": "a.avi"}}),
        ),
        patch("jabs.classifier.base.hash_file", return_value="hash"),
    ):
        clf = MultiClassClassifier.from_training_file(tmp_path / "train.h5", **n_jobs_kwargs)

    assert clf._classifier.n_jobs == expected_n_jobs


class TestPrediction:
    """Tests for predict and predict_proba."""

    def test_predict_returns_correct_shape(self, trained_clf, combined_features):
        """predict returns a 1-D array with one entry per row."""
        predictions = trained_clf.predict(combined_features)
        assert predictions.shape == (len(combined_features),)

    def test_predict_values_in_valid_range(self, trained_clf, combined_features):
        """predict outputs class indices in {-1, 0, 1, ..., N}."""
        n_classes = len(BEHAVIOR_NAMES)
        predictions = trained_clf.predict(combined_features)
        assert np.all((predictions >= -1) & (predictions <= n_classes))

    def test_predict_with_frame_indexes_fills_minus_one(self, trained_clf, combined_features):
        """Frames outside frame_indexes are set to -1."""
        frame_indexes = np.array([0, 1, 2], dtype=np.intp)
        predictions = trained_clf.predict(combined_features, frame_indexes=frame_indexes)
        assert np.all(predictions[3:] == -1)
        # the listed frames keep their real predictions
        np.testing.assert_array_equal(predictions[:3], trained_clf.predict(combined_features)[:3])

    def test_predict_proba_shape(self, trained_clf, combined_features):
        """predict_proba returns (n_frames, N+1) where N = len(behavior_names)."""
        proba = trained_clf.predict_proba(combined_features)
        assert proba.shape == (len(combined_features), len(BEHAVIOR_NAMES) + 1)

    def test_predict_proba_sums_to_one(self, trained_clf, combined_features):
        """Probabilities across classes sum to 1 for each frame."""
        proba = trained_clf.predict_proba(combined_features)
        np.testing.assert_allclose(proba.sum(axis=1), np.ones(len(combined_features)), atol=1e-5)

    def test_predict_proba_with_frame_indexes_zeros_missing(self, trained_clf, combined_features):
        """Frames outside frame_indexes have zero probability."""
        frame_indexes = np.array([0, 1], dtype=np.intp)
        proba = trained_clf.predict_proba(combined_features, frame_indexes=frame_indexes)
        assert np.all(proba[2:] == 0.0)
        # the listed frames keep their real probabilities
        np.testing.assert_allclose(proba[:2], trained_clf.predict_proba(combined_features)[:2])


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------


class TestSaveLoad:
    """Tests for MultiClassClassifier save and load."""

    def test_save_and_load_round_trip(self, trained_clf, combined_features, tmp_path):
        """Saving and loading produces identical predictions."""
        path = tmp_path / "multi.pkl"
        trained_clf.save(path)
        assert path.exists()

        clf2 = MultiClassClassifier(BEHAVIOR_NAMES)
        clf2.load(path)

        assert clf2.behavior_names == trained_clf.behavior_names
        assert clf2.classifier_type == trained_clf.classifier_type
        np.testing.assert_array_equal(
            trained_clf.predict(combined_features),
            clf2.predict(combined_features),
        )

    def test_load_non_multiclass_raises(self, tmp_path):
        """Loading a file that is not a MultiClassClassifier raises ValueError."""
        import joblib

        path = tmp_path / "bad.pkl"
        joblib.dump({"not": "a classifier"}, path)

        clf = MultiClassClassifier(BEHAVIOR_NAMES)
        with pytest.raises(ValueError, match="not an instance of MultiClassClassifier"):
            clf.load(path)

    def test_reset_persistence_identity_refreshes_hash_on_resave(self, trained_clf, tmp_path):
        """After mutating contents, reset + save records a hash matching the new file."""
        from jabs.core.utils import hash_file

        path = tmp_path / "multi.pkl"
        trained_clf.save(path)
        original_hash = trained_clf.classifier_hash

        # mutate persisted content, then reset identity before re-saving
        trained_clf.rename_behavior(BEHAVIOR_NAMES[0], "renamed")
        trained_clf.reset_persistence_identity()
        trained_clf.save(path)

        assert trained_clf.classifier_hash != original_hash
        assert trained_clf.classifier_hash == hash_file(path)


# ---------------------------------------------------------------------------
# leave_one_group_out / get_leave_one_group_out_max
# ---------------------------------------------------------------------------


class TestLeaveOneGroupOut:
    """Tests for MultiClassClassifier LOGO cross-validation helpers."""

    @pytest.fixture
    def multiclass_logo_data(self):
        """Three groups; each group has 2 of 3 behavior classes plus background.

        Group 0: classes 0 and 1 (30 samples each)
        Group 1: classes 0 and 2 (30 samples each)
        Group 2: classes 1 and 2 (30 samples each)

        No single group has all 3 classes, but the training set for any held-out
        group always contains all 3.
        """
        rng = np.random.default_rng(0)
        n = 30
        labels = np.array(
            [0] * n
            + [1] * n  # group 0
            + [0] * n
            + [2] * n  # group 1
            + [1] * n
            + [2] * n,  # group 2
            dtype=np.intp,
        )
        groups = np.array([0] * (2 * n) + [1] * (2 * n) + [2] * (2 * n))
        per_frame = pd.DataFrame({"f": rng.standard_normal(len(labels))})
        window = pd.DataFrame({"w": rng.standard_normal(len(labels))})
        return per_frame, window, labels, groups

    def test_yields_splits_when_no_group_has_all_classes(self, multiclass_logo_data):
        """LOGO succeeds even when no single group contains all classes."""
        per_frame, window, labels, groups = multiclass_logo_data
        splits = list(MultiClassClassifier.leave_one_group_out(per_frame, window, labels, groups))
        # every group has two classes above the threshold and the other two groups
        # supply all three classes for training, so each group is a valid test split
        assert len(splits) == 3

    def test_split_structure(self, multiclass_logo_data):
        """Each split dict has the expected keys."""
        per_frame, window, labels, groups = multiclass_logo_data
        split = next(MultiClassClassifier.leave_one_group_out(per_frame, window, labels, groups))
        for key in (
            "training_data",
            "training_labels",
            "test_data",
            "test_labels",
            "test_group",
            "feature_names",
        ):
            assert key in split

    def test_training_split_has_all_classes(self, multiclass_logo_data):
        """Every yielded split has all classes in the training portion."""
        per_frame, window, labels, groups = multiclass_logo_data
        all_classes = np.unique(labels)
        for split in MultiClassClassifier.leave_one_group_out(per_frame, window, labels, groups):
            for cls in all_classes:
                assert np.count_nonzero(split["training_labels"] == cls) > 0

    def test_get_leave_one_group_out_max(self, multiclass_logo_data):
        """get_leave_one_group_out_max counts groups that yield valid splits."""
        _, _, labels, groups = multiclass_logo_data
        max_splits = MultiClassClassifier.get_leave_one_group_out_max(labels, groups)
        assert max_splits == 3  # all three groups are valid test sets

    def test_get_leave_one_group_out_max_zero_when_training_incomplete(self):
        """Returns 0 when no split leaves a training set with all classes."""
        # Only 2 groups; each has only one class — training set always missing classes.
        labels = np.array([0] * 30 + [1] * 30, dtype=np.intp)
        groups = np.array([0] * 30 + [1] * 30)
        # group 0 test: training only has class 1; group 1 test: training only has class 0
        assert MultiClassClassifier.get_leave_one_group_out_max(labels, groups) == 0


# ---------------------------------------------------------------------------
# count_label_threshold / label_threshold_met
# ---------------------------------------------------------------------------


class TestLabelThreshold:
    """Tests for MultiClassClassifier.count_label_threshold and label_threshold_met.

    Test counts use 20 frames, matching ``classifier_utils.LABEL_THRESHOLD``.
    """

    def test_count_label_threshold_individual(self) -> None:
        """Valid-split counting matches multiclass LOGO constraints for per-identity groups."""
        counts_by_behavior = {
            "None": {
                "video_a.avi": {
                    0: {"fragmented_frame_counts": (20, 0)},
                    1: {"fragmented_frame_counts": (20, 0)},
                    2: {"fragmented_frame_counts": (20, 0)},
                }
            },
            "Walk": {
                "video_a.avi": {
                    0: {"fragmented_frame_counts": (20, 0)},
                    1: {"fragmented_frame_counts": (20, 0)},
                    2: {"fragmented_frame_counts": (20, 0)},
                }
            },
            "Run": {
                "video_a.avi": {
                    0: {"fragmented_frame_counts": (0, 0)},
                    1: {"fragmented_frame_counts": (20, 0)},
                    2: {"fragmented_frame_counts": (20, 0)},
                }
            },
        }

        valid = MultiClassClassifier.count_label_threshold(
            counts_by_behavior=counts_by_behavior,
            behavior_names=["None", "Walk", "Run"],
            cv_grouping_strategy=CrossValidationGroupingStrategy.INDIVIDUAL,
        )

        assert valid == 3

    def test_count_label_threshold_video_grouping(self) -> None:
        """Video grouping aggregates identities per video before validity checks."""
        counts_by_behavior = {
            "None": {
                "video_a.avi": {0: {"fragmented_frame_counts": (20, 0)}},
                "video_b.avi": {0: {"fragmented_frame_counts": (20, 0)}},
            },
            "Walk": {
                "video_a.avi": {0: {"fragmented_frame_counts": (20, 0)}},
                "video_b.avi": {0: {"fragmented_frame_counts": (20, 0)}},
            },
            "Run": {
                "video_a.avi": {0: {"fragmented_frame_counts": (20, 0)}},
                "video_b.avi": {0: {"fragmented_frame_counts": (0, 0)}},
            },
        }

        valid = MultiClassClassifier.count_label_threshold(
            counts_by_behavior=counts_by_behavior,
            behavior_names=["None", "Walk", "Run"],
            cv_grouping_strategy=CrossValidationGroupingStrategy.VIDEO,
        )

        assert valid == 1

    def test_count_label_threshold_filename_pattern(self) -> None:
        """Filename-pattern grouping merges videos sharing a key before validity checks."""
        counts_by_behavior = {
            "None": {
                "cage_1_day1.avi": {0: {"fragmented_frame_counts": (20, 0)}},
                "cage_1_day2.avi": {0: {"fragmented_frame_counts": (0, 0)}},
                "cage_2_day1.avi": {0: {"fragmented_frame_counts": (20, 0)}},
            },
            "Walk": {
                "cage_1_day1.avi": {0: {"fragmented_frame_counts": (20, 0)}},
                "cage_1_day2.avi": {0: {"fragmented_frame_counts": (0, 0)}},
                "cage_2_day1.avi": {0: {"fragmented_frame_counts": (20, 0)}},
            },
            "Run": {
                "cage_1_day1.avi": {0: {"fragmented_frame_counts": (10, 0)}},
                "cage_1_day2.avi": {0: {"fragmented_frame_counts": (10, 0)}},
                "cage_2_day1.avi": {0: {"fragmented_frame_counts": (20, 0)}},
            },
        }

        valid = MultiClassClassifier.count_label_threshold(
            counts_by_behavior=counts_by_behavior,
            behavior_names=["None", "Walk", "Run"],
            cv_grouping_strategy=CrossValidationGroupingStrategy.FILENAME_PATTERN,
            cv_grouping_regex=r"cage_(\d+)",
        )

        # cage 1 (merged across two videos): None=20, Walk=20, Run=20.
        # cage 2: None=20, Walk=20, Run=20. Each cage is a valid test split.
        assert valid == 2

    def test_count_label_threshold_filename_pattern_invalid_regex_returns_zero(self) -> None:
        """An empty or invalid filename-pattern regex yields no valid splits."""
        counts_by_behavior = {
            "None": {"cage_1.avi": {0: {"fragmented_frame_counts": (20, 0)}}},
            "Walk": {"cage_1.avi": {0: {"fragmented_frame_counts": (20, 0)}}},
        }
        for bad_regex in ("", "cage_("):
            assert (
                MultiClassClassifier.count_label_threshold(
                    counts_by_behavior=counts_by_behavior,
                    behavior_names=["None", "Walk"],
                    cv_grouping_strategy=CrossValidationGroupingStrategy.FILENAME_PATTERN,
                    cv_grouping_regex=bad_regex,
                )
                == 0
            )

    def test_count_label_threshold_empty_behavior_names_returns_zero(self) -> None:
        """No behaviors → no valid splits."""
        assert (
            MultiClassClassifier.count_label_threshold(
                counts_by_behavior={},
                behavior_names=[],
            )
            == 0
        )

    def test_label_threshold_met_requires_at_least_two_behaviors(self) -> None:
        """Returns False when fewer than two class names are supplied."""
        assert not MultiClassClassifier.label_threshold_met(
            counts_by_behavior={"None": {}},
            behavior_names=["None"],
            min_groups=1,
        )

    def test_label_threshold_met_true_when_min_groups_satisfied(self) -> None:
        """Returns True when valid-split count meets ``min_groups``."""
        counts_by_behavior = {
            "None": {
                "video_a.avi": {
                    0: {"fragmented_frame_counts": (20, 0)},
                    1: {"fragmented_frame_counts": (20, 0)},
                }
            },
            "Walk": {
                "video_a.avi": {
                    0: {"fragmented_frame_counts": (20, 0)},
                    1: {"fragmented_frame_counts": (20, 0)},
                }
            },
        }
        assert MultiClassClassifier.label_threshold_met(
            counts_by_behavior=counts_by_behavior,
            behavior_names=["None", "Walk"],
            min_groups=2,
            cv_grouping_strategy=CrossValidationGroupingStrategy.INDIVIDUAL,
        )

    def test_label_threshold_met_false_when_below_min_groups(self) -> None:
        """Returns False when ``min_groups`` exceeds the valid-split count."""
        counts_by_behavior = {
            "None": {"video_a.avi": {0: {"fragmented_frame_counts": (20, 0)}}},
            "Walk": {"video_a.avi": {0: {"fragmented_frame_counts": (20, 0)}}},
        }
        assert not MultiClassClassifier.label_threshold_met(
            counts_by_behavior=counts_by_behavior,
            behavior_names=["None", "Walk"],
            min_groups=5,
            cv_grouping_strategy=CrossValidationGroupingStrategy.INDIVIDUAL,
        )

    def test_label_threshold_met_single_group_without_cross_validation(self) -> None:
        """One group is trainable when cross-validation is turned off (k=0).

        A single group yields no valid LOGO split (the training folds would be
        empty), but with no cross-validation requested only the per-class label
        totals matter.
        """
        counts_by_behavior = {
            "None": {"cage_1_day1.avi": {0: {"fragmented_frame_counts": (20, 0)}}},
            "Walk": {"cage_1_day1.avi": {0: {"fragmented_frame_counts": (20, 0)}}},
        }
        kwargs = {
            "cv_grouping_strategy": CrossValidationGroupingStrategy.FILENAME_PATTERN,
            "cv_grouping_regex": r"cage_(\d+)",
        }
        assert (
            MultiClassClassifier.count_label_threshold(
                counts_by_behavior=counts_by_behavior,
                behavior_names=["None", "Walk"],
                **kwargs,
            )
            == 0
        )
        assert MultiClassClassifier.label_threshold_met(
            counts_by_behavior=counts_by_behavior,
            behavior_names=["None", "Walk"],
            min_groups=0,
            **kwargs,
        )
        assert not MultiClassClassifier.label_threshold_met(
            counts_by_behavior=counts_by_behavior,
            behavior_names=["None", "Walk"],
            min_groups=1,
            **kwargs,
        )

    def test_label_threshold_met_no_cv_still_requires_a_usable_regex(self) -> None:
        """k=0 does not waive the filename-pattern regex check.

        Feature collection compiles the regex whatever k is, so an empty or invalid
        pattern fails the training run; the button must stay disabled rather than
        hand the user a training error.
        """
        counts_by_behavior = {
            "None": {"cage_1.avi": {0: {"fragmented_frame_counts": (20, 0)}}},
            "Walk": {"cage_1.avi": {0: {"fragmented_frame_counts": (20, 0)}}},
        }
        for bad_regex in ("", "cage_("):
            assert not MultiClassClassifier.label_threshold_met(
                counts_by_behavior=counts_by_behavior,
                behavior_names=["None", "Walk"],
                min_groups=0,
                cv_grouping_strategy=CrossValidationGroupingStrategy.FILENAME_PATTERN,
                cv_grouping_regex=bad_regex,
            )

    def test_label_threshold_met_no_cv_still_requires_every_class(self) -> None:
        """k=0 does not waive the per-class label threshold."""
        counts_by_behavior = {
            "None": {"video_a.avi": {0: {"fragmented_frame_counts": (20, 0)}}},
            "Walk": {"video_a.avi": {0: {"fragmented_frame_counts": (20, 0)}}},
            "Run": {"video_a.avi": {0: {"fragmented_frame_counts": (5, 0)}}},
        }
        assert not MultiClassClassifier.label_threshold_met(
            counts_by_behavior=counts_by_behavior,
            behavior_names=["None", "Walk", "Run"],
            min_groups=0,
            cv_grouping_strategy=CrossValidationGroupingStrategy.VIDEO,
        )

    def test_label_threshold_met_no_cv_sums_labels_across_videos(self) -> None:
        """Without cross-validation, class totals may come from several videos."""
        counts_by_behavior = {
            "None": {
                "video_a.avi": {0: {"fragmented_frame_counts": (10, 0)}},
                "video_b.avi": {0: {"fragmented_frame_counts": (10, 0)}},
            },
            "Walk": {
                "video_a.avi": {0: {"fragmented_frame_counts": (20, 0)}},
                "video_b.avi": {0: {"fragmented_frame_counts": (0, 0)}},
            },
        }
        assert MultiClassClassifier.label_threshold_met(
            counts_by_behavior=counts_by_behavior,
            behavior_names=["None", "Walk"],
            min_groups=0,
            cv_grouping_strategy=CrossValidationGroupingStrategy.VIDEO,
        )


# ---------------------------------------------------------------------------
# Protocol compliance
# ---------------------------------------------------------------------------
