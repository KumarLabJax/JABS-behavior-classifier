"""Tests for saving trained classifiers and loading them again."""

from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd
import pytest

from jabs.classifier import (
    Classifier,
    ClassifierFeatureVersionError,
    ClassifierRebuildError,
    MultiClassClassifier,
    UnsupportedClassifierError,
    base,
    classifier_utils,
    factories,
    persistence,
)
from jabs.classifier.model_codecs import MODEL_CODECS
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierType
from jabs.core.utils import hash_file
from jabs.io.trained_classifier import (
    TrainedClassifierFormatError,
    TrainingSummary,
    read_classifier_info,
)
from jabs.project import TrackLabels
from jabs.scripts.classify import load_classifier_file

SETTINGS = {
    "window_size": 5,
    "social": True,
    "cm_units": False,
    "balance_labels": False,
    "symmetric_behavior": False,
    "static_objects": {"lixit": True},
    "postprocessing": [{"name": "stitching", "enabled": True, "params": {"max_gap": 5}}],
}

# one file per classifier type, saved by the first release with this format
SAVED_CLASSIFIERS = sorted((Path(__file__).parent / "saved_classifiers").glob("*.h5"))

# left out of the parametrization below only when the package is missing here
AVAILABLE_TYPES = sorted(factories.supported_classifier_types(multiclass=False))


@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    """600 rows of features on very different scales, some of them missing."""
    rng = np.random.default_rng(0)
    names = [f"base_features std_dev kp-{i}-left 0.1Hz-1.0Hz" for i in range(12)]
    values = rng.standard_normal((600, len(names))) * np.logspace(-3, 4, len(names))
    values[rng.random(values.shape) < 0.05] = np.nan
    return pd.DataFrame(values, columns=names)


@pytest.fixture(scope="module")
def class_index(features: pd.DataFrame) -> np.ndarray:
    """Class 0, 1 or 2 for each row, depending on several features."""
    scaled = np.nan_to_num(features.to_numpy() / np.logspace(-3, 4, features.shape[1]))
    return np.digitize(scaled[:, 0] + scaled[:, 1] * scaled[:, 2] + scaled[:, 8], [-0.5, 0.8])


def _train(
    multiclass: bool,
    classifier_type: ClassifierType,
    features: pd.DataFrame,
    class_index: np.ndarray,
) -> Classifier | MultiClassClassifier:
    """Return a trained binary or three-class classifier."""
    if not multiclass:
        classifier = Classifier(classifier_type, n_jobs=1)
        classifier.behavior_name = "Turning left"
        classifier.set_dict_settings(SETTINGS)
        classifier.train(
            {"training_data": features, "training_labels": (class_index == 2).astype(np.int8)},
            random_seed=1,
        )
        return classifier

    labels = {
        name: np.where(
            class_index == i, TrackLabels.Label.BEHAVIOR.value, TrackLabels.Label.NONE.value
        )
        for i, name in enumerate((MULTICLASS_NONE_BEHAVIOR, "Rearing", "Grooming"))
    }
    classifier = MultiClassClassifier(["Rearing", "Grooming"], classifier_type, n_jobs=1)
    classifier.train(
        {
            "per_frame": features.iloc[:, :6],
            "window": features.iloc[:, 6:],
            "labels_by_behavior": labels,
            "settings": SETTINGS,
        },
        random_seed=1,
    )
    return classifier


@pytest.fixture
def random_forest(features: pd.DataFrame, class_index: np.ndarray) -> Classifier:
    """A trained binary random forest."""
    return _train(False, ClassifierType.RANDOM_FOREST, features, class_index)


@pytest.fixture
def saved(random_forest: Classifier, tmp_path: Path) -> Path:
    """A file holding ``random_forest``."""
    path = tmp_path / "saved.h5"
    random_forest.save(path)
    return path


def test_every_classifier_type_has_a_codec() -> None:
    """A classifier type added to JABS must also be savable."""
    assert set(MODEL_CODECS) == set(ClassifierType)


@pytest.mark.parametrize("multiclass", [False, True], ids=["binary", "multiclass"])
@pytest.mark.parametrize("classifier_type", AVAILABLE_TYPES, ids=lambda t: t.name.lower())
def test_round_trip_keeps_the_classifier(
    classifier_type: ClassifierType,
    multiclass: bool,
    features: pd.DataFrame,
    class_index: np.ndarray,
    tmp_path: Path,
) -> None:
    """A loaded classifier is indistinguishable from the one saved."""
    original = _train(multiclass, classifier_type, features, class_index)
    path = tmp_path / "classifier.h5"

    original.save(path)
    loaded = type(original).from_file(path)

    assert type(loaded) is type(original)
    assert loaded.classifier_type == classifier_type
    assert loaded.feature_names == original.feature_names
    assert loaded.project_settings == SETTINGS
    if multiclass:
        assert loaded.behavior_names == ["Rearing", "Grooming"]
    else:
        assert loaded.behavior_name == "Turning left"
    # columns in another order, as a pose file with other features would give them
    shuffled = features[features.columns[::-1]]
    np.testing.assert_array_equal(loaded.predict_proba(shuffled), original.predict_proba(features))
    np.testing.assert_array_equal(loaded.predict(features), original.predict(features))
    assert loaded.get_feature_importance() == original.get_feature_importance()


def test_loaded_classifier_can_be_saved_again(
    saved: Path, features: pd.DataFrame, tmp_path: Path
) -> None:
    """A loaded classifier can be saved like a trained one."""
    loaded = Classifier.from_file(saved)
    loaded.save(tmp_path / "again.h5")

    again = Classifier.from_file(tmp_path / "again.h5")
    np.testing.assert_array_equal(again.predict_proba(features), loaded.predict_proba(features))


def test_saved_file_is_not_a_pickle(saved: Path) -> None:
    """Loading never goes through pickle, whatever the file is called."""
    renamed = saved.rename(saved.with_name("grooming.pickle"))
    assert h5py.is_hdf5(renamed)
    with pytest.raises(Exception):  # noqa: B017 - joblib's error depends on its version
        joblib.load(renamed)
    assert isinstance(load_classifier_file(renamed), Classifier)


@pytest.mark.parametrize("multiclass", [False, True], ids=["binary", "multiclass"])
def test_pickle_from_an_earlier_release_still_loads(
    multiclass: bool, features: pd.DataFrame, class_index: np.ndarray, tmp_path: Path
) -> None:
    """Earlier releases saved the classifier object itself with joblib."""
    original = _train(multiclass, ClassifierType.RANDOM_FOREST, features, class_index)
    path = tmp_path / "old.pickle"
    joblib.dump(original, path)

    for loaded in (type(original).from_file(path), load_classifier_file(path)):
        assert type(loaded) is type(original)
        np.testing.assert_array_equal(
            loaded.predict_proba(features), original.predict_proba(features)
        )


class _RunsCodeWhenUnpickled:
    """An object whose pickle creates a file when it is loaded."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def __reduce__(self) -> tuple:
        return Path.touch, (self._path,)


def test_pickle_can_be_refused_without_running_it(tmp_path: Path) -> None:
    """With allow_pickle=False a pickle from an untrusted source never runs."""
    evidence = tmp_path / "code-ran"
    path = tmp_path / "classifier.h5"
    joblib.dump(_RunsCodeWhenUnpickled(evidence), path)

    for load in (Classifier.from_file, MultiClassClassifier.from_file, load_classifier_file):
        with pytest.raises(TrainedClassifierFormatError, match="not a portable classifier"):
            load(path, allow_pickle=False)
    assert not evidence.exists()

    # the pickle does run code when it is allowed, so the check above means something
    pickle_path = path.rename(tmp_path / "classifier.pickle")
    with pytest.raises(ValueError, match="Unrecognized classifier type"):
        load_classifier_file(pickle_path)
    assert evidence.exists()


def test_pickle_named_h5_is_never_run(tmp_path: Path) -> None:
    """A file named like the portable format is not unpickled, even if pickles are allowed."""
    evidence = tmp_path / "code-ran"
    path = tmp_path / "classifier.h5"
    joblib.dump(_RunsCodeWhenUnpickled(evidence), path)

    for load in (Classifier.from_file, MultiClassClassifier.from_file, load_classifier_file):
        with pytest.raises(ValueError, match="refusing to unpickle"):
            load(path)
    assert not evidence.exists()


@pytest.mark.parametrize("multiclass", [False, True], ids=["binary", "multiclass"])
def test_training_summary_is_saved(
    multiclass: bool, features: pd.DataFrame, class_index: np.ndarray, tmp_path: Path
) -> None:
    """The seed and labeled frames per class are kept, also when saved again after loading."""
    original = _train(multiclass, ClassifierType.RANDOM_FOREST, features, class_index)
    counts = np.bincount(class_index if multiclass else class_index == 2).tolist()
    in_place = type(original)(["x"]) if multiclass else Classifier()

    original.save(tmp_path / "first.h5")
    in_place.load(tmp_path / "first.h5")
    in_place.save(tmp_path / "second.h5")

    for name in ("first.h5", "second.h5"):
        summary = read_classifier_info(tmp_path / name).training
        assert summary == TrainingSummary(seed=1, labeled_frames=counts)


@pytest.mark.parametrize(
    ("identities", "expected"),
    [((0, 1, 0), (2, 3)), ((None, None, None), (None, None))],
    ids=["grouped-by-individual", "grouped-otherwise"],
)
def test_training_file_is_recorded(
    random_forest: Classifier,
    tmp_path: Path,
    identities: tuple[int | None, ...],
    expected: tuple[int | None, int | None],
) -> None:
    """Videos and animals are counted only if the training file tells them apart."""
    training_file = tmp_path / "training.h5"
    training_file.write_bytes(b"training data")
    videos = ("a.avi", "a.avi", "b.avi")
    mapping = {
        group: {"identity": identity, "video": video}
        for group, (identity, video) in enumerate(zip(identities, videos, strict=True))
    }
    # a group none of the labels belong to
    mapping[3] = {"identity": identities[0], "video": "c.avi"}

    random_forest._record_training_file(training_file, np.array([0, 0, 1, 2]), mapping)
    random_forest.save(tmp_path / "classifier.h5")

    summary = read_classifier_info(tmp_path / "classifier.h5").training
    assert (summary.n_videos, summary.n_identities) == expected
    assert summary.training_file_hash == hash_file(training_file)
    assert summary.seed == 1


def test_single_class_random_forest_round_trip(features: pd.DataFrame, tmp_path: Path) -> None:
    """A forest trained on one class has no splits, and still loads."""
    original = Classifier(ClassifierType.RANDOM_FOREST, n_jobs=1)
    original.behavior_name = "Turning left"
    original.set_dict_settings(SETTINGS)
    original.train(
        {"training_data": features, "training_labels": np.zeros(len(features), dtype=np.int8)},
        random_seed=1,
    )
    path = tmp_path / "classifier.h5"

    original.save(path)
    loaded = Classifier.from_file(path)

    np.testing.assert_array_equal(loaded.predict_proba(features), original.predict_proba(features))


def test_settings_round_trip_exactly(random_forest: Classifier, tmp_path: Path) -> None:
    """Settings that HDF5 has no exact type for come back as they were saved."""
    settings = {**SETTINGS, "none": None, "text": "abc", "pair": [1, 2], "empty": {}}
    random_forest.set_dict_settings(settings)
    path = tmp_path / "classifier.h5"

    random_forest.save(path)

    assert Classifier.from_file(path).project_settings == settings


def test_load_keeps_the_thread_limit(saved: Path) -> None:
    """Loading in place predicts with the threads this instance was given."""
    classifier = Classifier(n_jobs=3)
    classifier.load(saved)
    assert classifier._classifier.n_jobs == 3


def test_load_refuses_the_other_kind_of_classifier(saved: Path) -> None:
    """A binary file does not load as a multi-class classifier."""
    with pytest.raises(ValueError, match="not an instance of MultiClassClassifier"):
        MultiClassClassifier.from_file(saved)


def test_load_accepts_a_file_from_another_release(
    saved: Path, features: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the feature version ties a file to a release, not any other version."""
    expected = Classifier.from_file(saved).predict_proba(features)
    with h5py.File(saved, "r+") as h5:
        h5.attrs["app_version"] = "99.0.0"
        h5["library_versions"].attrs["scikit-learn"] = "99.0.0"
    monkeypatch.setattr(Classifier, "_VERSION", Classifier._VERSION + 1)

    np.testing.assert_array_equal(Classifier.from_file(saved).predict_proba(features), expected)


@pytest.mark.parametrize("path", SAVED_CLASSIFIERS, ids=lambda path: path.stem)
def test_files_saved_by_earlier_releases_load(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Classifiers people have already saved keep loading and predicting the same.

    ``from_file`` replays the predictions stored in each file. Never regenerate these
    files to make this test pass: a failure means a release can no longer read
    classifiers saved by an earlier one. Add files if the format changes.
    """
    info = read_classifier_info(path)
    if ClassifierType(info.classifier_type) not in AVAILABLE_TYPES:
        pytest.skip(f"{info.classifier_type} is not available")
    # the files are about the format, so they stay valid when features change
    monkeypatch.setattr(base, "_current_feature_version", lambda: info.feature_version)

    assert load_classifier_file(path).feature_names


def test_every_classifier_type_has_a_file_from_an_earlier_release() -> None:
    """The test above covers every classifier type."""
    types = {read_classifier_info(path).classifier_type for path in SAVED_CLASSIFIERS}
    assert types == {classifier_type.value for classifier_type in ClassifierType}


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_load_notices_features_cleaned_differently(
    saved: Path, value: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A release that treats missing or infinite values differently refuses the file."""
    clean_features = classifier_utils.clean_features

    def clean_differently(features: pd.DataFrame, classifier_type: ClassifierType) -> pd.DataFrame:
        affected = features.isna() if np.isnan(value) else features == value
        return clean_features(features, classifier_type).mask(affected, 1e6)

    monkeypatch.setattr(classifier_utils, "clean_features", clean_differently)
    with pytest.raises(ClassifierRebuildError, match="predictions differ"):
        Classifier.from_file(saved)


def test_save_refuses_an_untrained_classifier(tmp_path: Path) -> None:
    """There is no model to save before training."""
    with pytest.raises(ValueError, match="has not been trained"):
        Classifier().save(tmp_path / "classifier.h5")
    assert not list(tmp_path.iterdir())


def test_save_refuses_a_type_changed_since_training(
    random_forest: Classifier, tmp_path: Path
) -> None:
    """The trained model must be of the type the file would name."""
    random_forest.set_classifier(ClassifierType.HIST_GRADIENT_BOOSTING)
    with pytest.raises(ValueError, match="has not been trained"):
        random_forest.save(tmp_path / "classifier.h5")


@pytest.mark.parametrize("allow_pickle", [True, False])
@pytest.mark.parametrize("name", ["missing.h5", "missing.pickle", "directory"])
def test_missing_file_or_directory_is_reported_as_such(
    tmp_path: Path, name: str, allow_pickle: bool
) -> None:
    """A mistyped path is not mistaken for a classifier in the wrong format."""
    (tmp_path / "directory").mkdir()
    expected = IsADirectoryError if name == "directory" else FileNotFoundError
    for load in (Classifier.from_file, load_classifier_file):
        with pytest.raises(expected):
            load(tmp_path / name, allow_pickle=allow_pickle)


def test_load_refuses_a_file_without_check_rows(
    saved: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model that cannot be checked is not used."""
    with h5py.File(saved, "r+") as h5:
        for name in ("features", "probabilities"):
            rows = h5[f"check/{name}"][:0]
            del h5[f"check/{name}"]
            h5[f"check/{name}"] = rows
    # scikit-learn refuses empty input itself, other libraries return nothing
    monkeypatch.setattr(persistence, "_check_output", lambda *_: np.empty((0, 2)))
    with pytest.raises(ClassifierRebuildError):
        Classifier.from_file(saved)


def test_load_refuses_another_feature_version(saved: Path) -> None:
    """A model for other features is refused, as it is from a pickle."""
    with h5py.File(saved, "r+") as h5:
        h5.attrs["feature_version"] -= 1
    with pytest.raises(ClassifierFeatureVersionError, match="retrain"):
        Classifier.from_file(saved)


def test_load_refuses_an_unknown_classifier_type(saved: Path) -> None:
    """A type from a later JABS is reported by name."""
    with h5py.File(saved, "r+") as h5:
        h5.attrs["classifier_type"] = "Future Forest"
    with pytest.raises(UnsupportedClassifierError, match="Future Forest"):
        Classifier.from_file(saved)


def test_load_names_a_missing_package(saved: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A type whose package is not installed says which package, and how to get it."""
    with h5py.File(saved, "r+") as h5:
        h5.attrs["classifier_type"] = ClassifierType.LIGHTGBM.value
    monkeypatch.setattr(
        factories, "supported_classifier_types", lambda **_: {ClassifierType.RANDOM_FOREST}
    )
    with pytest.raises(UnsupportedClassifierError, match=r"'lightgbm'.*extra-classifiers"):
        Classifier.from_file(saved)


def test_load_refuses_a_model_that_predicts_differently(saved: Path) -> None:
    """A model that does not reproduce the original's output is never returned."""
    with h5py.File(saved, "r+") as h5:
        thresholds = h5["model/threshold"]
        thresholds[:] = -thresholds[:]
    with pytest.raises(ClassifierRebuildError, match="predictions differ"):
        Classifier.from_file(saved)


def test_load_reports_a_model_the_library_cannot_rebuild(saved: Path) -> None:
    """A failure inside the library names the file and both library versions."""
    with h5py.File(saved, "r+") as h5:
        del h5["model/threshold"]
        h5["library_versions"].attrs["scikit-learn"] = "9.8.7"
    with pytest.raises(
        ClassifierRebuildError, match=r"saved\.h5, trained with scikit-learn 9\.8\.7"
    ):
        Classifier.from_file(saved)


def test_loader_refuses_other_hdf5_files(tmp_path: Path) -> None:
    """A training data file passed as a classifier is refused by name."""
    path = tmp_path / "grooming_training.h5"
    with h5py.File(path, "w") as h5:
        h5.attrs["classifier_type"] = ClassifierType.RANDOM_FOREST.value
    with pytest.raises(TrainedClassifierFormatError, match=r"grooming_training\.h5 is not"):
        load_classifier_file(path)


def test_check_rows_tell_models_apart(random_forest: Classifier) -> None:
    """The stored check rows reach enough leaves to give varied predictions."""
    rows = persistence._check_features(len(random_forest.feature_names))
    output = persistence._check_output(random_forest, rows, random_forest.feature_names)
    assert len(np.unique(output[:, 1])) > persistence._N_CHECK_ROWS // 2
