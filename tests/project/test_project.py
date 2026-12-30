import gzip
import json
import logging
import os
import pickle
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import h5py
import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from jabs.bale.examined_store import ExaminedBoutStore
from jabs.classifier import Classifier, MultiClassClassifier, included_row_mask
from jabs.classifier.protocols import ClassifierProtocol
from jabs.core.constants import CLASSIFIER_MODE_KEY, MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import (
    ClassifierMode,
    CrossValidationGroupingStrategy,
    PoseCapability,
    ProjectDistanceUnit,
)
from jabs.core.utils import hash_file, hide_stderr
from jabs.feature_extraction import FEATURE_VERSION
from jabs.io.pose_estimation.conversion_cache import ensure_converted
from jabs.project import Project, VideoLabels
from jabs.project.prediction_manager import MULTICLASS_PREDICTION_KEY
from jabs.project.project_utils import to_safe_name
from jabs.project.track_labels import TrackLabels


class _PathRecordingClassifier(ClassifierProtocol):
    """Minimal classifier test double that records save/load paths."""

    def __init__(self) -> None:
        self.saved_path: Path | None = None
        self.loaded_path: Path | None = None

    @property
    def feature_names(self) -> list[str] | None:
        """Return no feature names for this path-only test double."""
        return None

    def train(self, data: dict, random_seed: int | None = None) -> None:
        """Ignore training calls; tests only exercise save/load paths."""

    def predict(
        self,
        features: pd.DataFrame,
        frame_indexes: npt.NDArray[np.intp] | None = None,
    ) -> npt.NDArray[np.int8]:
        """Return an empty prediction array for protocol compatibility."""
        return np.array([], dtype=np.int8)

    def predict_proba(
        self,
        features: pd.DataFrame,
        frame_indexes: npt.NDArray[np.intp] | None = None,
    ) -> npt.NDArray[np.float32]:
        """Return an empty probability array for protocol compatibility."""
        return np.array([], dtype=np.float32)

    def save(self, path: Path) -> None:
        """Record the save path and create a placeholder classifier file."""
        self.saved_path = path
        path.write_text("classifier", encoding="utf-8")

    def load(self, path: Path) -> None:
        """Record the load path and raise OSError when the file is missing."""
        self.loaded_path = path
        if not path.exists():
            raise OSError(f"Classifier does not exist: {path}")


@pytest.fixture(autouse=True, scope="session")
def patch_session_tracker():
    """Patch the SessionTracker to avoid side effects during tests."""
    with patch("jabs.project.session_tracker.SessionTracker.__del__", return_value=None):
        yield


@pytest.fixture(scope="module")
def project_with_data(tmp_path_factory: pytest.TempPathFactory):
    """Fixture to create a project with empty video file and annotations in a temp directory."""
    _EXISTING_PROJ_PATH = tmp_path_factory.mktemp("project_with_data")
    _FILENAMES: list[str] = ["test_file_1.avi", "test_file_2.avi"]

    # filenames of some sample pose files in the test/data directory.
    # must be at least as long as _FILENAMES
    _POSE_FILES: list[str] = [
        "identity_with_no_data_pose_est_v3.h5",
        "sample_pose_est_v3.h5",
    ]

    test_data_dir = Path(__file__).parent.parent / "data"

    for i, name in enumerate(_FILENAMES):
        # make a stub for the .avi file in the project directory
        (_EXISTING_PROJ_PATH / name).touch()

        # copy the sample pose_est files
        pose_filename = name.replace(".avi", "_pose_est_v3.h5")
        pose_path = _EXISTING_PROJ_PATH / pose_filename
        pose_source = test_data_dir / _POSE_FILES[i]

        shutil.copy(pose_source, pose_path)

    # set up a format 1 project directory, then place a format 1 label file in it
    Project(
        _EXISTING_PROJ_PATH,
        enable_video_check=False,
        enable_session_tracker=False,
        new_label_format=1,
    )

    # Create a mock pose_est object with required methods
    mock_pose_est = MagicMock()
    mock_pose_est.identity_mask.return_value = np.full(10000, 1, dtype=bool)

    # create an annotation
    labels = VideoLabels(_FILENAMES[0], 10000)
    walking_labels = labels.get_track_labels("0", "Walking")
    walking_labels.label_behavior(100, 200)
    walking_labels.label_behavior(500, 1000)
    walking_labels.label_not_behavior(1001, 2000)

    # and manually place the .json file in the project directory
    with (
        _EXISTING_PROJ_PATH / "jabs" / "annotations" / Path(_FILENAMES[0]).with_suffix(".json")
    ).open("w", newline="\n") as f:
        json.dump(labels.as_dict(mock_pose_est), f)

    # open project
    project = Project(_EXISTING_PROJ_PATH, enable_video_check=False, enable_session_tracker=False)

    return project


def test_create(tmp_path: Path) -> None:
    """test creating a new empty Project"""
    project_dir = tmp_path / "test_project_dir"
    project = Project(project_dir, enable_session_tracker=False, validate_project_dir=False)

    # make sure that the empty project directory was created
    assert project_dir.exists()

    # make sure the jabs directory was created
    assert project.project_paths.jabs_dir.exists()

    # make sure the jabs/annotations directory was created
    assert project.project_paths.annotations_dir.exists()

    # make sure the jabs/predictions directory was created
    assert project.project_paths.prediction_dir.exists()


def test_project_can_be_sent_to_a_worker_process(tmp_path: Path) -> None:
    """update-pose and update-labels pickle projects; the copy can read and save settings."""
    project = _bare_project(tmp_path)
    project.settings_manager.on_outside_change = lambda: None
    project.settings_manager.save_behavior("Walk", {"window_size": 9})

    copied = pickle.loads(pickle.dumps(project))

    assert copied.settings_manager.get_behavior("Walk")["window_size"] == 9
    copied.settings_manager.save_behavior("Run", {})
    assert set(Project(tmp_path, enable_session_tracker=False).settings["behavior"]) == {
        "Walk",
        "Run",
    }


def test_get_video_list(project_with_data):
    """get list of video files in an existing project"""
    assert project_with_data.video_manager.videos == ["test_file_1.avi", "test_file_2.avi"]


def test_load_annotations(project_with_data):
    """test loading annotations from a saved project"""
    mock_pose_est = MagicMock()
    mock_pose_est.identity_mask.return_value = np.full(10000, 1, dtype=bool)
    mock_pose_est.num_frames = 10000

    labels = project_with_data.video_manager.load_video_labels("test_file_1.avi")

    with (
        project_with_data.dir
        / "jabs"
        / "annotations"
        / Path("test_file_1.avi").with_suffix(".json")
    ).open("r") as f:
        dict_from_file = json.load(f)

    assert len(project_with_data.video_manager.videos) == 2

    # The labeler is stamped onto the file by Project.save_annotations (which another test
    # on this shared project may already have called); it is not part of VideoLabels.
    dict_from_file.pop("labeler", None)

    # check to see that calling as_dict() on the VideoLabels object
    # matches what was used to load the annotation track from disk
    assert labels.as_dict(mock_pose_est) == dict_from_file


def test_save_annotations(project_with_data):
    """test saving annotations"""
    mock_pose_est = MagicMock()
    mock_pose_est.identity_mask.return_value = np.full(10000, 1, dtype=bool)
    mock_pose_est.num_frames = 10000

    labels = project_with_data.video_manager.load_video_labels("test_file_1.avi")
    assert labels is not None
    walking_labels = labels.get_track_labels("0", "Walking")

    # make some changes
    walking_labels.label_behavior(5000, 5500)

    # save changes
    project_with_data.save_annotations(labels, mock_pose_est)

    # make sure the .json file in the project directory matches the new
    # state
    with (
        project_with_data.dir
        / "jabs"
        / "annotations"
        / Path("test_file_1.avi").with_suffix(".json")
    ).open("r") as f:
        dict_from_file = json.load(f)

    # need to add the project labeler to the labels dict
    labels_as_dict = labels.as_dict(mock_pose_est)
    labels_as_dict["labeler"] = project_with_data.labeler

    assert labels_as_dict == dict_from_file


def test_load_annotations_bad_filename(project_with_data):
    """test load annotations for a file that doesn't exist raises ValueError"""
    with pytest.raises(ValueError):
        project_with_data.video_manager.load_video_labels("bad_filename.avi")


def test_no_saved_video_labels(project_with_data):
    """test loading labels for a video with no saved labels returns None"""
    assert project_with_data.video_manager.load_video_labels("test_file_2.avi") is None


def test_bad_video_file(project_with_data):
    """Opt-in up-front video check raises IOError when a video can't be opened."""
    with pytest.raises(IOError), hide_stderr():
        _ = Project(
            project_with_data.dir,
            enable_video_check=True,
            enable_session_tracker=False,
        )


def test_load_defers_video_frame_check_by_default(project_with_data):
    """By default the video frame-count check is deferred.

    The fixture's ``.avi`` files are empty stubs that cannot be opened, so the
    opt-in path raises IOError (see ``test_bad_video_file``). With the default
    (deferred) behavior no video file is opened, so the project loads cleanly.
    """
    project = Project(project_with_data.dir, enable_session_tracker=False)
    assert set(project.video_manager.videos) == {"test_file_1.avi", "test_file_2.avi"}


def test_project_capabilities(project_with_data):
    """dummy project's v3 and v4 pose files are both social, neither has segmentation"""
    assert project_with_data.feature_manager.capabilities == frozenset({PoseCapability.SOCIAL})


def test_can_use_social_true(project_with_data):
    """test that can_use_social_features is True when social features are enabled"""
    assert project_with_data.feature_manager.can_use_social_features


def test_project_load_pose_from_custom_pose_dir(tmp_path):
    """Project.load_pose_est should resolve pose from pose_dir, not project_dir."""
    project_root = tmp_path / "project"
    video_dir = tmp_path / "videos"
    pose_dir = tmp_path / "poses"
    project_root.mkdir()
    video_dir.mkdir()
    pose_dir.mkdir()

    (video_dir / "video1.avi").touch()

    test_data_dir = Path(__file__).parent.parent / "data"
    shutil.copy(test_data_dir / "sample_pose_est_v4.h5", pose_dir / "video1_pose_est_v4.h5")

    project = Project(
        project_root,
        enable_video_check=False,
        enable_session_tracker=False,
        validate_project_dir=False,
        video_dir=video_dir,
        pose_dir=pose_dir,
    )

    pose = project.load_pose_est(project.video_manager.video_path("video1.avi"))

    assert Path(pose.pose_file) == pose_dir / "video1_pose_est_v4.h5"


def test_rename_behavior_raises_if_new_name_exists(tmp_path) -> None:
    """Test that renaming a behavior to an existing name raises a ValueError."""
    project = Project(
        tmp_path,
        enable_video_check=False,
        enable_session_tracker=False,
        validate_project_dir=False,
    )

    # Seed settings with two behaviors: one to rename, and one that already exists
    existing_settings = {
        "window_size": 5,
        "balance_labels": True,
        "symmetric_behavior": False,
    }
    project.settings_manager.save_behavior("Existing", existing_settings)
    project.settings_manager.save_behavior("Old", existing_settings)

    # Attempt to rename "Old" -> "Existing" should raise
    with pytest.raises(ValueError):
        project.rename_behavior("Old", "Existing")

    # Ensure behaviors are unchanged after the failed rename
    names = set(project.settings_manager.behavior_names)
    assert "Existing" in names
    assert "Old" in names


# ---------------------------------------------------------------------------
# save_classifier / load_classifier
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "behavior", "expected_filename"),
    [
        (ClassifierMode.BINARY, "Groom & Rear", f"{to_safe_name('Groom & Rear')}.h5"),
        (ClassifierMode.MULTICLASS, None, "_multiclass.h5"),
    ],
    ids=["binary-one-file-per-behavior", "multiclass-reserved-file"],
)
def test_save_classifier_uses_mode_specific_path(
    tmp_path: Path, mode: ClassifierMode, behavior: str | None, expected_filename: str
) -> None:
    """Binary save stays one file per behavior; multi-class uses one reserved file.

    Args:
        tmp_path: Temporary directory for the project.
        mode: Classifier mode configured on the project.
        behavior: Behavior name passed to ``save_classifier``, if any.
        expected_filename: Classifier file name expected in the classifier directory.
    """
    project = _bare_project(tmp_path)
    if mode == ClassifierMode.MULTICLASS:
        project.settings_manager.save_project_file({"settings": {CLASSIFIER_MODE_KEY: mode.value}})
    classifier = _PathRecordingClassifier()

    project.save_classifier(classifier, behavior)

    expected_path = project.classifier_dir / expected_filename
    assert classifier.saved_path == expected_path
    assert expected_path.exists()


def test_save_classifier_binary_requires_behavior(tmp_path: Path) -> None:
    """Binary classifier storage needs a behavior name for path selection."""
    project = Project(
        tmp_path,
        enable_video_check=False,
        enable_session_tracker=False,
        validate_project_dir=False,
    )
    classifier = _PathRecordingClassifier()

    with pytest.raises(ValueError, match="behavior is required"):
        project.save_classifier(classifier)


@pytest.mark.parametrize(
    ("mode", "behavior", "expected_filename", "file_exists"),
    [
        (ClassifierMode.BINARY, "Groom & Rear", f"{to_safe_name('Groom & Rear')}.h5", True),
        (
            ClassifierMode.BINARY,
            "Missing Behavior",
            f"{to_safe_name('Missing Behavior')}.h5",
            False,
        ),
        (ClassifierMode.MULTICLASS, "Ignored Behavior", "_multiclass.h5", True),
        (ClassifierMode.MULTICLASS, None, "_multiclass.h5", False),
    ],
    ids=["binary-existing", "binary-missing", "multiclass-existing", "multiclass-missing"],
)
def test_load_classifier_uses_mode_specific_path(
    tmp_path: Path,
    mode: ClassifierMode,
    behavior: str | None,
    expected_filename: str,
    file_exists: bool,
) -> None:
    """Load reads the mode-specific classifier file, and returns False if there is none.

    Args:
        tmp_path: Temporary directory for the project.
        mode: Classifier mode configured on the project.
        behavior: Behavior name passed to ``load_classifier``, if any.
        expected_filename: Classifier file name expected in the classifier directory.
        file_exists: Whether the classifier file is created before loading.
    """
    project = _bare_project(tmp_path)
    if mode == ClassifierMode.MULTICLASS:
        project.settings_manager.save_project_file({"settings": {CLASSIFIER_MODE_KEY: mode.value}})
    classifier = _PathRecordingClassifier()
    expected_path = project.classifier_dir / expected_filename
    if file_exists:
        expected_path.write_text("classifier", encoding="utf-8")

    assert project.load_classifier(classifier, behavior) is file_exists
    assert classifier.loaded_path == (expected_path if file_exists else None)


def _trained_multiclass(behavior_names: list[str]) -> MultiClassClassifier:
    """Return a multi-class classifier trained on a few made-up frames."""
    classifier = MultiClassClassifier(behavior_names)
    values = np.repeat(np.arange(len(behavior_names)), 10)
    features = pd.DataFrame({"a": values.astype(float), "b": 0.0})
    label = TrackLabels.Label
    classifier.train(
        {
            "per_frame": features[["a"]],
            "window": features[["b"]],
            "labels_by_behavior": {
                name: np.where(values == i, label.BEHAVIOR.value, label.NONE.value)
                for i, name in enumerate(behavior_names)
            },
        }
    )
    return classifier


@pytest.mark.parametrize(
    ("saved_time", "pickle_time", "expected"),
    [
        (None, 100, "Walk.pickle"),
        (200, 100, "Walk.h5"),
        (100, 200, "Walk.pickle"),
    ],
    ids=["only-pickle", "pickle-is-older", "pickle-is-newer"],
)
def test_load_classifier_reads_a_pickle_from_an_earlier_release(
    tmp_path: Path, saved_time: int | None, pickle_time: int, expected: str
) -> None:
    """An old pickle is loaded unless this release has saved the classifier since."""
    project = _bare_project(tmp_path)
    for name, modified in (("Walk.h5", saved_time), ("Walk.pickle", pickle_time)):
        if modified is not None:
            path = project.classifier_dir / name
            path.touch()
            os.utime(path, (modified, modified))
    classifier = _PathRecordingClassifier()

    on_outdated = MagicMock()
    assert project.load_classifier(classifier, "Walk", on_outdated)
    assert classifier.loaded_path == project.classifier_dir / expected
    on_outdated.assert_not_called()


@pytest.mark.parametrize(
    ("saved_time", "pickle_time"), [(200, 100), (100, 200)], ids=["h5-newer", "pickle-newer"]
)
def test_load_classifier_falls_back_to_the_other_file(
    tmp_path: Path, saved_time: int, pickle_time: int
) -> None:
    """When the newer file cannot be loaded here, the other one is."""
    project = _bare_project(tmp_path)
    for name, modified in (("Walk.h5", saved_time), ("Walk.pickle", pickle_time)):
        path = project.classifier_dir / name
        path.touch()
        os.utime(path, (modified, modified))
    newer = "Walk.h5" if saved_time > pickle_time else "Walk.pickle"
    older = "Walk.pickle" if newer == "Walk.h5" else "Walk.h5"
    loaded: list[str] = []

    def load(path: Path) -> None:
        if path.name == newer:
            raise ValueError("cannot load")
        loaded.append(path.name)

    classifier = _PathRecordingClassifier()
    on_outdated = MagicMock()
    with patch.object(classifier, "load", side_effect=load):
        assert project.load_classifier(classifier, "Walk", on_outdated)
    assert loaded == [older]
    on_outdated.assert_called_once_with()


def test_load_classifier_reports_a_damaged_file(tmp_path: Path) -> None:
    """A classifier file that exists but cannot be read is an error, not a missing file."""
    project = _bare_project(tmp_path)
    (project.classifier_dir / "Walk.h5").write_bytes(b"\x89HDF\r\n\x1a\n truncated")

    with pytest.raises(OSError):
        project.load_classifier(Classifier(), "Walk")


def test_save_classifier_replaces_a_pickle_from_an_earlier_release(tmp_path: Path) -> None:
    """Retraining leaves no outdated pickle of the same behavior behind."""
    project = _bare_project(tmp_path)
    (project.classifier_dir / "Walk.pickle").touch()
    (project.classifier_dir / "Run.pickle").touch()

    project.save_classifier(_PathRecordingClassifier(), "Walk")

    assert {path.name for path in project.classifier_dir.iterdir()} == {"Walk.h5", "Run.pickle"}


def test_failed_save_keeps_the_pickle_from_an_earlier_release(tmp_path: Path) -> None:
    """The old classifier is only removed once its replacement exists."""
    project = _bare_project(tmp_path)
    old = project.classifier_dir / "Walk.pickle"
    old.touch()
    classifier = _PathRecordingClassifier()

    with (
        patch.object(classifier, "save", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        project.save_classifier(classifier, "Walk")

    assert old.exists()


@pytest.mark.parametrize("suffix", [".h5", ".pickle"])
def test_rename_and_archive_behavior_move_the_classifier(tmp_path: Path, suffix: str) -> None:
    """Both kinds of saved classifier follow a rename and are removed by an archive."""
    project = _make_project_with_mock_vm(tmp_path, {})
    project.settings_manager.save_behavior("Walk", {})
    _write_outdated(_trained_binary("Walk"), project.classifier_dir / f"Walk{suffix}")

    project.rename_behavior("Walk", "Stroll")
    assert [path.name for path in project.classifier_dir.iterdir()] == [f"Stroll{suffix}"]

    project.archive_behavior("Stroll")
    assert not list(project.classifier_dir.iterdir())


def test_rename_behavior_with_an_unusable_setting_renames_everything(tmp_path: Path) -> None:
    """A stored value JABS can't use doesn't stop a rename after the files were changed."""
    _bare_project(tmp_path)
    project_file = tmp_path / "jabs" / "project.json"
    content = json.loads(project_file.read_text())
    content["behavior"] = {"Walk": {"window_size": "big", "social": "no"}}
    project_file.write_text(json.dumps(content))
    project = _make_project_with_mock_vm(tmp_path, {})
    project.save_classifier(_trained_binary("Walk"), "Walk")

    project.rename_behavior("Walk", "Stroll")

    assert [path.name for path in project.classifier_dir.iterdir()] == ["Stroll.h5"]
    assert json.loads(project_file.read_text())["behavior"] == {
        "Stroll": {"window_size": "big", "social": "no"}
    }


def _trained_binary(behavior: str) -> Classifier:
    """Return a binary classifier trained on a few made-up frames."""
    values = np.repeat([0.0, 1.0], 20)
    classifier = Classifier()
    classifier.behavior_name = behavior
    classifier.set_dict_settings({"window_size": 5})
    classifier.train(
        {
            "training_data": pd.DataFrame({"a": values}),
            "training_labels": values.astype(np.int8),
        }
    )
    return classifier


# ---------------------------------------------------------------------------
# saved_classifier_info
# ---------------------------------------------------------------------------


def test_saved_classifier_info_describes_a_binary_classifier(tmp_path: Path) -> None:
    """The type, mode and settings are read from the classifier file."""
    project = _bare_project(tmp_path)
    classifier = _trained_binary("Walk")
    project.save_classifier(classifier, "Walk")

    info = project.saved_classifier_info("Walk")

    assert info is not None
    assert info.classifier_mode is ClassifierMode.BINARY
    assert info.classifier_type == classifier.classifier_type.value
    assert list(info.behavior_names) == ["Walk"]
    assert info.window_size == 5
    assert info.feature_version == FEATURE_VERSION


def test_saved_classifier_info_describes_the_multiclass_classifier(tmp_path: Path) -> None:
    """In multi-class mode the project's one classifier is described; behavior is ignored."""
    project = _bare_project(tmp_path)
    project.settings_manager.save_project_file(
        {"settings": {CLASSIFIER_MODE_KEY: ClassifierMode.MULTICLASS.value}}
    )
    project.save_classifier(_trained_multiclass(["Walk", "Run"]))

    info = project.saved_classifier_info("Ignored")

    assert info is not None
    assert info.classifier_mode is ClassifierMode.MULTICLASS
    assert list(info.behavior_names) == ["Walk", "Run"]


@pytest.mark.parametrize("pickle_loads", [True, False], ids=["pickle-loads", "pickle-fails"])
@pytest.mark.parametrize(
    ("saved_time", "pickle_time"),
    [(None, None), (None, 100), (200, 100), (100, 200)],
    ids=["none-saved", "only-pickle", "pickle-is-older", "pickle-is-newer"],
)
def test_saved_classifier_info_describes_only_the_file_in_use(
    tmp_path: Path, saved_time: int | None, pickle_time: int | None, pickle_loads: bool
) -> None:
    """The HDF5 file is described when load_classifier would use it, and no pickle is."""
    project = _bare_project(tmp_path)
    if saved_time is not None:
        project.save_classifier(_trained_binary("Walk"), "Walk")
        saved = project.classifier_dir / "Walk.h5"
        os.utime(saved, (saved_time, saved_time))
    if pickle_time is not None:
        pickle = project.classifier_dir / "Walk.pickle"
        if pickle_loads:
            joblib.dump(_trained_binary("Walk"), pickle)
        else:
            pickle.write_bytes(b"")
        os.utime(pickle, (pickle_time, pickle_time))
    used: list[str] = []
    if saved_time is not None:
        with patch.object(Classifier, "load", autospec=True, side_effect=Classifier.load) as load:
            project.load_classifier(Classifier(), "Walk")
        used = [Path(call.args[1]).name for call in load.call_args_list]

    described = project.saved_classifier_info("Walk") is not None

    # the last file load_classifier tried is the one it uses
    assert described is (used[-1:] == ["Walk.h5"])


def test_saved_classifier_info_reports_a_damaged_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A file that isn't a classifier is logged and described as None."""
    project = _bare_project(tmp_path)
    (project.classifier_dir / "Walk.h5").write_text("not a classifier", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        assert project.saved_classifier_info("Walk") is None

    assert "Unable to read classifier" in caplog.text


@pytest.mark.parametrize("damage", ["missing-dataset", "unknown-mode", "wrong-type"])
def test_saved_classifier_info_reports_a_file_with_damaged_contents(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, damage: str
) -> None:
    """A classifier file whose contents can't be read is logged and described as None."""
    project = _bare_project(tmp_path)
    project.save_classifier(_trained_binary("Walk"), "Walk")
    with h5py.File(project.classifier_dir / "Walk.h5", "a") as hf:
        if damage == "unknown-mode":
            hf.attrs["classifier_mode"] = "bogus"
        else:
            del hf["behavior_names"]
            if damage == "wrong-type":
                hf["behavior_names"] = [1, 2]

    with caplog.at_level(logging.WARNING):
        assert project.saved_classifier_info("Walk") is None

    assert "Unable to read classifier" in caplog.text


def test_saved_classifier_info_binary_requires_behavior(tmp_path: Path) -> None:
    """Binary mode needs a behavior to find the classifier."""
    with pytest.raises(ValueError, match="behavior is required"):
        _bare_project(tmp_path).saved_classifier_info()


def _write_outdated(classifier: Classifier | MultiClassClassifier, path: Path) -> bytes:
    """Save a classifier as one from another feature version, and return the file's contents.

    It can't be loaded, but has to be retrained anyway, so it doesn't stop a rename.
    """
    classifier._feature_version = FEATURE_VERSION - 1
    if path.suffix == ".pickle":
        joblib.dump(classifier, path)
    else:
        classifier.save(path)
    return path.read_bytes()


def _binary_project_with_predictions(
    tmp_path: Path, behavior: str, pickled: bool = False
) -> tuple[Project, Path]:
    """Return a project with a trained classifier, and predictions it made for one video.

    A second video has predictions made by an earlier classifier for the same behavior.
    """
    project = _make_project_with_mock_vm(tmp_path, {"current.avi": None, "earlier.avi": None})
    project.settings_manager.save_behavior(behavior, {})
    classifier = _trained_binary(behavior)
    safe_name = to_safe_name(behavior)
    if pickled:
        path = project.classifier_dir / f"{safe_name}.pickle"
        joblib.dump(classifier, path)
    else:
        path = project.classifier_dir / f"{safe_name}.h5"
        project.save_classifier(classifier, behavior)

    for video, classifier_hash in (("current", hash_file(path)), ("earlier", "earlier-hash")):
        with h5py.File(project.project_paths.prediction_dir / f"{video}.h5", "w") as hf:
            group = hf.create_group(f"predictions/{safe_name}")
            group["predicted_class"] = np.array([[0, 1, 1]])
            group.attrs["classifier_file"] = path.name
            group.attrs["classifier_hash"] = classifier_hash
    return project, path


@pytest.mark.parametrize("pickled", [False, True], ids=["saved", "old-pickle"])
@pytest.mark.parametrize(
    ("old_name", "new_name"),
    [("Walk", "Stroll"), ("Walk fast", "Walk_fast")],
    ids=["other-file-name", "same-file-name"],
)
def test_rename_behavior_binary_updates_classifier_and_predictions(
    tmp_path: Path, old_name: str, new_name: str, pickled: bool
) -> None:
    """The new name is written into the classifier, and its predictions follow it.

    Two names can have the same safe name, and so the same files.
    """
    project, old_path = _binary_project_with_predictions(tmp_path, old_name, pickled)
    old_file_name = old_path.name

    project.rename_behavior(old_name, new_name)

    new_path = project.classifier_dir / f"{to_safe_name(new_name)}.h5"
    assert list(project.classifier_dir.iterdir()) == [new_path]
    assert Classifier.from_file(new_path).behavior_name == new_name

    expected_attrs = {
        "current": (new_path.name, hash_file(new_path)),
        # made by a classifier that is gone, so it must not be credited to this one
        "earlier": (old_file_name, "earlier-hash"),
    }
    for video, expected in expected_attrs.items():
        with h5py.File(project.project_paths.prediction_dir / f"{video}.h5", "r") as hf:
            assert list(hf["predictions"]) == [to_safe_name(new_name)]
            group = hf[f"predictions/{to_safe_name(new_name)}"]
            np.testing.assert_array_equal(group["predicted_class"], [[0, 1, 1]])
            assert (group.attrs["classifier_file"], group.attrs["classifier_hash"]) == expected


def test_rename_behavior_binary_with_an_outdated_classifier(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """It has to be retrained anyway, so it is logged and does not stop the rename."""
    project, path = _binary_project_with_predictions(tmp_path, "Walk")
    contents = _write_outdated(_trained_binary("Walk"), path)

    with caplog.at_level("WARNING", logger="jabs.project.project"):
        project.rename_behavior("Walk", "Stroll")

    assert "still holds the old behavior name" in caplog.text
    assert (project.classifier_dir / "Stroll.h5").read_bytes() == contents
    assert project.settings_manager.behavior_names == ["Stroll"]
    with h5py.File(project.project_paths.prediction_dir / "current.h5", "r") as hf:
        assert list(hf["predictions"]) == ["Stroll"]


def test_rename_behavior_with_an_outdated_pickle_of_another_version(tmp_path: Path) -> None:
    """One this JABS can't unpickle either has to be retrained anyway, so it stops nothing."""
    project = _make_project_with_mock_vm(tmp_path, {})
    project.settings_manager.save_behavior("Walk", {})
    classifier = _trained_binary("Walk")
    classifier._version -= 1
    contents = _write_outdated(classifier, project.classifier_dir / "Walk.pickle")

    project.rename_behavior("Walk", "Stroll")

    assert project.settings_manager.behavior_names == ["Stroll"]
    assert (project.classifier_dir / "Stroll.pickle").read_bytes() == contents


def test_rename_behavior_binary_with_a_classifier_that_cannot_be_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed save is logged and does not stop the rename half way.

    The predictions still name the classifier file, which was renamed but not rewritten.
    """
    project, path = _binary_project_with_predictions(tmp_path, "Walk")
    contents = path.read_bytes()

    def refuse(*args: object, **kwargs: object) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Classifier, "save", refuse)
    with caplog.at_level("WARNING", logger="jabs.project.project"):
        project.rename_behavior("Walk", "Stroll")

    assert "could not be saved" in caplog.text
    assert project.settings_manager.behavior_names == ["Stroll"]
    new_path = project.classifier_dir / "Stroll.h5"
    assert new_path.read_bytes() == contents
    with h5py.File(project.project_paths.prediction_dir / "current.h5", "r") as hf:
        attrs = hf["predictions/Stroll"].attrs
        assert (attrs["classifier_file"], attrs["classifier_hash"]) == (
            "Stroll.h5",
            hash_file(new_path),
        )


def test_rename_behavior_binary_leaves_another_behaviors_files_alone(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Names with the same file name share a classifier and predictions, which are kept."""
    project, path = _binary_project_with_predictions(tmp_path, "Walk_fast")
    project.settings_manager.save_behavior("Walk fast", {})
    contents = path.read_bytes()

    with caplog.at_level("WARNING", logger="jabs.project.project"):
        project.rename_behavior("Walk fast", "Stroll")

    assert "'Walk_fast' uses them too" in caplog.text
    assert sorted(project.settings_manager.behavior_names) == ["Stroll", "Walk_fast"]
    assert list(project.classifier_dir.iterdir()) == [path]
    assert path.read_bytes() == contents
    for video in ("current", "earlier"):
        with h5py.File(project.project_paths.prediction_dir / f"{video}.h5", "r") as hf:
            assert list(hf["predictions"]) == ["Walk_fast"]


def test_rename_behavior_binary_repoints_a_hash_stored_as_bytes(tmp_path: Path) -> None:
    """A classifier hash written as a byte string by another tool still matches."""
    project, path = _binary_project_with_predictions(tmp_path, "Walk")
    with h5py.File(project.project_paths.prediction_dir / "current.h5", "r+") as hf:
        hf["predictions/Walk"].attrs["classifier_hash"] = np.bytes_(hash_file(path))

    project.rename_behavior("Walk", "Stroll")

    new_path = project.classifier_dir / "Stroll.h5"
    with h5py.File(project.project_paths.prediction_dir / "current.h5", "r") as hf:
        attrs = hf["predictions/Stroll"].attrs
        assert (attrs["classifier_file"], attrs["classifier_hash"]) == (
            "Stroll.h5",
            hash_file(new_path),
        )


@pytest.mark.parametrize("pickled", [False, True], ids=["newer-pickle", "newer-h5"])
def test_rename_behavior_binary_keeps_a_newer_outdated_classifier(
    tmp_path: Path, pickled: bool
) -> None:
    """The older classifier that does load neither replaces it nor gets its predictions."""
    project, older = _binary_project_with_predictions(tmp_path, "Walk", pickled)
    newer = older.with_suffix(".h5" if pickled else ".pickle")
    _write_outdated(_trained_binary("Walk"), newer)
    os.utime(older, (100, 100))
    os.utime(newer, (200, 200))
    contents = {older.suffix: older.read_bytes(), newer.suffix: newer.read_bytes()}
    old_hash = hash_file(older)

    project.rename_behavior("Walk", "Stroll")

    renamed = {path.name: path.read_bytes() for path in project.classifier_dir.iterdir()}
    assert renamed == {f"Stroll{suffix}": content for suffix, content in contents.items()}
    with h5py.File(project.project_paths.prediction_dir / "current.h5", "r") as hf:
        attrs = hf["predictions/Stroll"].attrs
        # the file that made them was renamed but not rewritten
        assert (attrs["classifier_file"], attrs["classifier_hash"]) == (
            f"Stroll{older.suffix}",
            old_hash,
        )


@pytest.mark.parametrize(
    ("saved", "leftover"), [(".pickle", ".h5"), (".h5", ".pickle")], ids=["pickle", "h5"]
)
def test_rename_behavior_removes_another_behaviors_leftover_classifier(
    tmp_path: Path, saved: str, leftover: str
) -> None:
    """A classifier left at the new name cannot be loaded instead of the renamed one."""
    project = _make_project_with_mock_vm(tmp_path, {})
    project.settings_manager.save_behavior("Foo", {})
    contents = _write_outdated(_trained_binary("Foo"), project.classifier_dir / f"Foo{saved}")
    (project.classifier_dir / f"Walk{leftover}").write_text("archived Walk")

    project.rename_behavior("Foo", "Walk")

    assert [path.name for path in project.classifier_dir.iterdir()] == [f"Walk{saved}"]
    assert (project.classifier_dir / f"Walk{saved}").read_bytes() == contents


@pytest.mark.parametrize("suffix", [".h5", ".pickle"])
def test_rename_behavior_that_changes_only_case_keeps_the_classifier(
    tmp_path: Path, suffix: str
) -> None:
    """Both names are the same file on a case-insensitive file system."""
    project = _make_project_with_mock_vm(tmp_path, {})
    project.settings_manager.save_behavior("walk", {})
    _write_outdated(_trained_binary("walk"), project.classifier_dir / f"walk{suffix}")

    project.rename_behavior("walk", "Walk")

    assert [path.name for path in project.classifier_dir.iterdir()] == [f"Walk{suffix}"]


def test_rename_behavior_multiclass_converts_an_old_pickle(tmp_path: Path) -> None:
    """Renaming rewrites the shared classifier, so an old pickle becomes a new file."""
    project = _make_project_with_mock_vm(tmp_path, {})
    project.settings_manager.save_project_file(
        {"settings": {CLASSIFIER_MODE_KEY: ClassifierMode.MULTICLASS.value}}
    )
    for name in ("Walk", "Run"):
        project.settings_manager.save_behavior(name, {})
    joblib.dump(
        _trained_multiclass(["Walk", "Run"]), project.classifier_dir / "_multiclass.pickle"
    )

    project.rename_behavior("Walk", "Stroll")

    assert [path.name for path in project.classifier_dir.iterdir()] == ["_multiclass.h5"]
    renamed = MultiClassClassifier.from_file(project.classifier_dir / "_multiclass.h5")
    assert renamed.behavior_names == ["Stroll", "Run"]


def test_rename_behavior_multiclass_with_an_outdated_classifier(tmp_path: Path) -> None:
    """It has to be retrained anyway, so it is left alone and does not stop the rename."""
    project = _make_project_with_mock_vm(tmp_path, {})
    project.settings_manager.save_project_file(
        {"settings": {CLASSIFIER_MODE_KEY: ClassifierMode.MULTICLASS.value}}
    )
    for name in ("Walk", "Run"):
        project.settings_manager.save_behavior(name, {})
    path = project.classifier_dir / "_multiclass.h5"
    contents = _write_outdated(_trained_multiclass(["Walk", "Run"]), path)

    project.rename_behavior("Walk", "Stroll")

    assert set(project.settings_manager.behavior_names) == {"Stroll", "Run"}
    assert path.read_bytes() == contents


@pytest.mark.parametrize("unloadable", ["only", "newest"])
@pytest.mark.parametrize("mode", list(ClassifierMode))
def test_rename_behavior_refuses_a_classifier_in_use_that_cannot_be_loaded(
    tmp_path: Path, mode: ClassifierMode, unloadable: str
) -> None:
    """It may load on another computer, where it would no longer match the project.

    An older classifier that does load is not the one the project uses, so it doesn't help.
    """
    project, _ = _binary_project_with_predictions(tmp_path, "Walk")
    project.settings_manager.save_behavior("Run", {})
    project.settings_manager.save_project_file({"settings": {CLASSIFIER_MODE_KEY: mode.value}})
    _trained_multiclass(["Walk", "Run"]).save(project.classifier_dir / "_multiclass.h5")
    group_name = to_safe_name(MULTICLASS_PREDICTION_KEY)
    _write_prediction_group(
        project, "current", group_name, [MULTICLASS_NONE_BEHAVIOR, "Walk", "Run"]
    )
    stem = "_multiclass" if mode == ClassifierMode.MULTICLASS else "Walk"
    path = project.classifier_dir / f"{stem}.h5"
    if unloadable == "newest":
        os.utime(path, (100, 100))
        path = path.with_suffix(".pickle")
    path.write_bytes(b"trained elsewhere")
    paths = project.project_paths
    files = [*paths.classifier_dir.iterdir(), *paths.prediction_dir.iterdir(), paths.project_file]
    before = {file: file.read_bytes() for file in files}

    with pytest.raises(ValueError, match=f"{path.name} can't be loaded here"):
        project.rename_behavior("Walk", "Stroll")

    after = [*paths.classifier_dir.iterdir(), *paths.prediction_dir.iterdir(), paths.project_file]
    assert {file: file.read_bytes() for file in after} == before


@pytest.mark.parametrize("outdated", ["_multiclass.pickle", "_multiclass.h5"])
def test_rename_behavior_multiclass_keeps_a_newer_outdated_classifier(
    tmp_path: Path, outdated: str
) -> None:
    """The older classifier isn't the one the project uses, so neither file is changed.

    The predictions are not credited to the older classifier either.
    """
    project = _make_project_with_mock_vm(tmp_path, {"video1.avi": None})
    project.settings_manager.save_project_file(
        {"settings": {CLASSIFIER_MODE_KEY: ClassifierMode.MULTICLASS.value}}
    )
    for name in ("Walk", "Run"):
        project.settings_manager.save_behavior(name, {})
    h5 = project.classifier_dir / "_multiclass.h5"
    pickle = project.classifier_dir / "_multiclass.pickle"
    newer, older = (pickle, h5) if outdated == pickle.name else (h5, pickle)
    if older == h5:
        _trained_multiclass(["Walk", "Run"]).save(h5)
    else:
        joblib.dump(_trained_multiclass(["Walk", "Run"]), pickle)
    _write_outdated(_trained_multiclass(["Walk", "Run"]), newer)
    os.utime(older, (100, 100))
    os.utime(newer, (200, 200))
    before = {path: (path.read_bytes(), path.stat().st_mtime) for path in (newer, older)}
    pred_file = project.project_paths.prediction_dir / "video1.h5"
    group_name = f"predictions/{to_safe_name(MULTICLASS_PREDICTION_KEY)}"
    with h5py.File(pred_file, "w") as hf:
        group = hf.create_group(group_name)
        group.attrs["classifier_hash"] = "hash of the newer file"
        group["class_names"] = [MULTICLASS_NONE_BEHAVIOR, "Walk", "Run"]

    project.rename_behavior("Walk", "Stroll")

    assert {path: (path.read_bytes(), path.stat().st_mtime) for path in before} == before
    with h5py.File(pred_file, "r") as hf:
        assert hf[group_name].attrs["classifier_hash"] == "hash of the newer file"
        assert hf[group_name]["class_names"].asstr()[1] == "Stroll"


# ---------------------------------------------------------------------------
# get_overlapping_behavior_label_videos
# ---------------------------------------------------------------------------


def _make_project_with_mock_vm(tmp_path: Path, videos_and_labels: dict) -> Project:
    """Return a Project whose VideoManager is replaced by a mock.

    Args:
        tmp_path: Temporary directory for the project.
        videos_and_labels: Mapping of video filename → VideoLabels | None.
    """
    project = Project(
        tmp_path,
        enable_video_check=False,
        enable_session_tracker=False,
        validate_project_dir=False,
        new_label_format=1,
    )
    mock_vm = MagicMock()
    mock_vm.videos = list(videos_and_labels.keys())
    mock_vm.video_path.side_effect = lambda v: tmp_path / v
    mock_vm.load_video_labels.side_effect = lambda v, pose=None: videos_and_labels[v]
    for video, labels in videos_and_labels.items():
        if labels is not None:
            project.annotation_store.save_document(video, labels.as_dict(None))
    project._video_manager = mock_vm
    project.load_pose_est = MagicMock(return_value=MagicMock())
    project.save_annotations = MagicMock()
    return project


def _labels_with_blocks(blocks: dict[str, tuple[int, int]]) -> VideoLabels:
    """Return 100-frame VideoLabels with one BEHAVIOR block per behavior on identity "0".

    Args:
        blocks: Mapping of behavior name to the inclusive ``(start, end)`` frames labeled.
    """
    labels = VideoLabels("video1.avi", 100)
    for behavior, (start, end) in blocks.items():
        labels.get_track_labels("0", behavior).label_behavior(start, end)
    return labels


@pytest.mark.parametrize(
    "videos_and_labels",
    [
        {},
        {"video1.avi": None},
        {"video1.avi": _labels_with_blocks({"Walk": (10, 20)})},
        {"video1.avi": _labels_with_blocks({"Walk": (10, 20), "Run": (30, 40)})},
    ],
    ids=[
        "no-videos",
        "video-without-labels",
        "single-behavior",
        "two-behaviors-on-different-frames",
    ],
)
def test_overlapping_labels_no_conflict_returns_empty(
    tmp_path: Path, videos_and_labels: dict[str, VideoLabels | None]
) -> None:
    """Returns an empty list when no video has two behaviors sharing a labeled frame.

    Args:
        tmp_path: Temporary directory for the project.
        videos_and_labels: Mapping of video filename to the labels its mock load returns.
    """
    project = _make_project_with_mock_vm(tmp_path, videos_and_labels)
    assert project.get_overlapping_behavior_label_videos() == []


def test_overlapping_labels_conflict_detected(tmp_path: Path) -> None:
    """Two behaviors share a labeled frame on the same identity - conflict detected."""
    labels = VideoLabels("video1.avi", 100)
    track_a = labels.get_track_labels("0", "Walk")
    track_a.label_behavior(10, 30)
    track_b = labels.get_track_labels("0", "Run")
    track_b.label_behavior(20, 40)  # overlaps frames 20-30
    project = _make_project_with_mock_vm(tmp_path, {"video1.avi": labels})
    assert project.get_overlapping_behavior_label_videos() == ["video1.avi"]


def test_overlapping_labels_none_behavior_is_a_conflict(tmp_path: Path) -> None:
    """A behavior and the None behavior sharing a BEHAVIOR-labeled frame is a conflict.

    This keeps the validator consistent with classifier_utils.merge_labels(),
    which raises ValueError for the same condition at training time.
    """
    labels = VideoLabels("video1.avi", 100)
    track_none = labels.get_track_labels("0", MULTICLASS_NONE_BEHAVIOR)
    track_none.label_behavior(10, 20)
    track_walk = labels.get_track_labels("0", "Walk")
    track_walk.label_behavior(15, 25)  # overlaps frames 15-20 with None
    project = _make_project_with_mock_vm(tmp_path, {"video1.avi": labels})
    assert project.get_overlapping_behavior_label_videos() == ["video1.avi"]


def test_overlapping_labels_multiple_videos_sorted(tmp_path: Path) -> None:
    """Conflicting filenames are returned sorted."""

    def _conflicting_labels(name: str) -> VideoLabels:
        lbl = VideoLabels(name, 100)
        lbl.get_track_labels("0", "Walk").label_behavior(10, 30)
        lbl.get_track_labels("0", "Run").label_behavior(20, 40)
        return lbl

    clean = VideoLabels("aaa.avi", 100)
    clean.get_track_labels("0", "Walk").label_behavior(10, 20)

    project = _make_project_with_mock_vm(
        tmp_path,
        {
            "zzz.avi": _conflicting_labels("zzz.avi"),
            "aaa.avi": clean,
            "mmm.avi": _conflicting_labels("mmm.avi"),
        },
    )
    assert project.get_overlapping_behavior_label_videos() == ["mmm.avi", "zzz.avi"]


# ---------------------------------------------------------------------------
# save_predictions probability-array shape
# ---------------------------------------------------------------------------


def _prediction_test_pose(num_identities: int, num_frames: int):
    """Minimal pose stand-in exposing the attributes save_predictions reads."""
    return type(
        "PoseLike",
        (object,),
        {
            "num_identities": num_identities,
            "num_frames": num_frames,
            "pose_file": "video1_pose_est_v6.h5",
            "hash": "posehash",
            "identity_to_track": None,
            "external_identities": None,
        },
    )()


def _prediction_test_classifier():
    """Minimal classifier stand-in exposing the metadata write_predictions reads."""
    return type(
        "Classifier",
        (object,),
        {"classifier_file": "_multiclass.h5", "classifier_hash": "clshash"},
    )()


def _bare_project(tmp_path: Path) -> Project:
    """Return an empty format 1 project: the tests using it store format 1 documents."""
    return Project(
        tmp_path,
        enable_video_check=False,
        enable_session_tracker=False,
        validate_project_dir=False,
        new_label_format=1,
    )


def test_save_predictions_multiclass_empty_allocates_per_class_shape(tmp_path: Path) -> None:
    """An empty multi-class video still allocates a (n_id, n_frames, n_classes) prob array.

    Shape is derived from class_names, not from sniffing a sample probability
    array, so an empty ``probabilities`` dict no longer falls through to a binary
    2D shape (which would then fail BehaviorPrediction's shape validation).
    """
    project = _bare_project(tmp_path)
    class_names = [MULTICLASS_NONE_BEHAVIOR, "Walk", "Run"]

    project.save_predictions(
        _prediction_test_pose(2, 5),
        "video1.avi",
        {},
        {},
        MULTICLASS_PREDICTION_KEY,
        _prediction_test_classifier(),
        class_names=class_names,
    )

    safe = to_safe_name(MULTICLASS_PREDICTION_KEY)
    with h5py.File(project.project_paths.prediction_dir / "video1.h5", "r") as hf:
        assert hf[f"predictions/{safe}/probabilities"].shape == (2, 5, 3)


def test_save_predictions_multiclass_writes_per_class_probabilities(tmp_path: Path) -> None:
    """Non-empty multi-class predictions write the per-identity per-class matrices."""
    project = _bare_project(tmp_path)
    class_names = [MULTICLASS_NONE_BEHAVIOR, "Walk", "Run"]
    predictions = {0: np.array([1, 0, 2], dtype=np.int8)}
    probabilities = {
        0: np.array([[0.1, 0.8, 0.1], [0.7, 0.2, 0.1], [0.2, 0.3, 0.5]], dtype=np.float32)
    }

    project.save_predictions(
        _prediction_test_pose(1, 3),
        "video1.avi",
        predictions,
        probabilities,
        MULTICLASS_PREDICTION_KEY,
        _prediction_test_classifier(),
        class_names=class_names,
    )

    safe = to_safe_name(MULTICLASS_PREDICTION_KEY)
    with h5py.File(project.project_paths.prediction_dir / "video1.h5", "r") as hf:
        probs = hf[f"predictions/{safe}/probabilities"][()]
    assert probs.shape == (1, 3, 3)
    np.testing.assert_allclose(probs[0], probabilities[0])


def test_save_predictions_multiclass_rejects_misshaped_probabilities(tmp_path: Path) -> None:
    """A per-identity probability array that doesn't match (n_frames, n_classes) raises.

    Guards against a mis-shaped array (e.g. 1D or (n_frames, 1)) broadcasting
    silently into the class-sized allocation instead of failing.
    """
    project = _bare_project(tmp_path)
    class_names = [MULTICLASS_NONE_BEHAVIOR, "Walk", "Run"]
    predictions = {0: np.array([1, 0, 2], dtype=np.int8)}
    # 1D probabilities would broadcast across the 3 class columns without a check
    probabilities = {0: np.array([0.9, 0.4, 0.8], dtype=np.float32)}

    with pytest.raises(ValueError, match="probability array for identity 0"):
        project.save_predictions(
            _prediction_test_pose(1, 3),
            "video1.avi",
            predictions,
            probabilities,
            MULTICLASS_PREDICTION_KEY,
            _prediction_test_classifier(),
            class_names=class_names,
        )


def test_save_predictions_binary_allocates_scalar_shape(tmp_path: Path) -> None:
    """Binary predictions (no class_names) allocate a 2D (n_id, n_frames) prob array."""
    project = _bare_project(tmp_path)
    predictions = {0: np.array([1, 0, 1], dtype=np.int8)}
    probabilities = {0: np.array([0.9, 0.4, 0.8], dtype=np.float32)}

    project.save_predictions(
        _prediction_test_pose(1, 3),
        "video1.avi",
        predictions,
        probabilities,
        "Walk",
        _prediction_test_classifier(),
    )

    with h5py.File(project.project_paths.prediction_dir / "video1.h5", "r") as hf:
        assert hf["predictions/Walk/probabilities"].shape == (1, 3)


# ---------------------------------------------------------------------------
# videos excluded from training
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("strategy", "regex"),
    [
        (CrossValidationGroupingStrategy.INDIVIDUAL, None),
        (CrossValidationGroupingStrategy.VIDEO, None),
        (CrossValidationGroupingStrategy.FILENAME_PATTERN, r"cage_\d+"),
    ],
    ids=["individual", "video", "filename"],
)
@pytest.mark.parametrize("multiclass", [False, True], ids=["binary", "multiclass"])
def test_labeled_features_mark_every_row_of_an_excluded_video(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    strategy: CrossValidationGroupingStrategy,
    regex: str | None,
    multiclass: bool,
) -> None:
    """An excluded video's rows are marked even when its group has videos that are not."""
    rows = {"cage_1_a.avi": 2, "cage_1_b.avi": 3, "cage_2_a.avi": 1}
    project = _bare_project(tmp_path)
    project.settings_manager.save_behavior("Walk", {"window_size": 3})
    project.settings_manager.set_video_excluded("cage_1_b.avi", True)
    project._video_manager = MagicMock()
    project._video_manager.videos = list(rows)

    def _collect(jobs: list[dict], *_args: object) -> dict[str, dict]:
        """Return one identity's rows per video, with the row count as the feature value."""
        results = {}
        for job in jobs:
            n = rows[job["video"]]
            labels = np.ones(n, dtype=np.int8)
            results[job["video"]] = {
                "per_frame": [pd.DataFrame({"f": np.full(n, n)})],
                "window": [pd.DataFrame({"w": np.full(n, n)})],
                "labels": [labels],
                "labels_by_behavior": [{"Walk": labels}],
                "group_keys": [(job["video"], 0)],
            }
        return results

    monkeypatch.setattr(project, "_collect_features_parallel", _collect)
    monkeypatch.setattr(project, "_usable", list)
    monkeypatch.setattr(
        project, "_build_feature_load_job_base", lambda video, _settings: {"video": video}
    )
    if multiclass:
        features, _ = project.get_multiclass_labeled_features(
            grouping_strategy=strategy, grouping_regex=regex, behavior_settings={}
        )
    else:
        features, _ = project.get_labeled_features(
            "Walk", grouping_strategy=strategy, grouping_regex=regex
        )

    mask = included_row_mask(features)

    assert mask is not None
    assert mask.tolist() == [True, True, False, False, False, True]
    assert features["per_frame"]["f"][mask].tolist() == [2, 2, 1]


def test_rename_behavior_multiclass_updates_classifier_and_predictions(tmp_path: Path) -> None:
    """In multi-class mode, rename updates the shared classifier and prediction class_names.

    The single ``_multiclass.h5`` and the per-video ``class_names`` dataset
    are not behavior-keyed, so they must be updated in place rather than moved.
    """
    project = _make_project_with_mock_vm(tmp_path, {"video1.avi": None})
    project.settings_manager.save_project_file(
        {"settings": {CLASSIFIER_MODE_KEY: ClassifierMode.MULTICLASS.value}}
    )
    project.settings_manager.save_behavior("Walk", {})
    project.settings_manager.save_behavior("Run", {})

    # save a real multi-class classifier under the reserved filename
    classifier_path = project.classifier_dir / "_multiclass.h5"
    _trained_multiclass(["Walk", "Run"]).save(classifier_path)

    # write a prediction file holding the shared multi-class class_names dataset
    # plus classifier metadata referencing the pre-rename file
    safe_multiclass = to_safe_name(MULTICLASS_PREDICTION_KEY)
    pred_file = project.project_paths.prediction_dir / "video1.h5"
    with h5py.File(pred_file, "w") as hf:
        group = hf.create_group(f"predictions/{safe_multiclass}")
        group.attrs["classifier_file"] = "_multiclass.h5"
        group.attrs["classifier_hash"] = hash_file(classifier_path)
        group.create_dataset(
            "class_names",
            data=np.array([MULTICLASS_NONE_BEHAVIOR, "Walk", "Run"], dtype=object),
            dtype=h5py.string_dtype(encoding="utf-8"),
        )

    project.rename_behavior("Walk", "Standing")

    # classifier behavior names updated in place (class index order preserved)
    reloaded = MultiClassClassifier.from_file(classifier_path)
    assert reloaded.behavior_names == ["Standing", "Run"]

    # the rewritten file's recorded hash matches its new contents (not stale)
    assert reloaded.classifier_hash == hash_file(classifier_path)

    # prediction class_names dataset updated, None class untouched, and the
    # group's classifier metadata repointed at the rewritten file
    with h5py.File(pred_file, "r") as hf:
        group = hf[f"predictions/{safe_multiclass}"]
        names = [v.decode("utf-8") for v in group["class_names"][()]]
        assert group.attrs["classifier_hash"] == reloaded.classifier_hash
        assert group.attrs["classifier_file"] == reloaded.classifier_file
    assert names == [MULTICLASS_NONE_BEHAVIOR, "Standing", "Run"]

    # project settings reflect the rename
    assert "Standing" in project.settings_manager.behavior_names
    assert "Walk" not in project.settings_manager.behavior_names


def _write_prediction_group(
    project: Project, video: str, name: str, class_names: list[str] | None = None, **attrs: str
) -> Path:
    """Add a prediction group with the given attributes to a video's prediction file."""
    path = project.project_paths.prediction_dir / f"{video}.h5"
    with h5py.File(path, "a") as hf:
        group = hf.create_group(f"predictions/{name}")
        group.attrs.update(attrs)
        if class_names is not None:
            group.create_dataset("class_names", data=class_names, dtype=h5py.string_dtype())
    return path


def test_rename_behavior_multiclass_keeps_the_record_of_an_earlier_classifier(
    tmp_path: Path,
) -> None:
    """Predictions an earlier classifier made are not credited to the current one."""
    project = _make_project_with_mock_vm(tmp_path, {"video1.avi": None})
    project.settings_manager.save_project_file(
        {"settings": {CLASSIFIER_MODE_KEY: ClassifierMode.MULTICLASS.value}}
    )
    for name in ("Walk", "Run"):
        project.settings_manager.save_behavior(name, {})
    _trained_multiclass(["Walk", "Run"]).save(project.classifier_dir / "_multiclass.h5")
    group_name = to_safe_name(MULTICLASS_PREDICTION_KEY)
    names = [MULTICLASS_NONE_BEHAVIOR, "Walk", "Run"]
    path = _write_prediction_group(
        project, "video1", group_name, names, classifier_file="old", classifier_hash="earlier"
    )

    project.rename_behavior("Walk", "Stroll")

    with h5py.File(path, "r") as hf:
        group = hf[f"predictions/{group_name}"]
        assert group["class_names"].asstr()[1] == "Stroll"
        assert (group.attrs["classifier_file"], group.attrs["classifier_hash"]) == (
            "old",
            "earlier",
        )


@pytest.mark.parametrize("mode", list(ClassifierMode))
def test_rename_behavior_updates_the_files_of_both_modes(
    tmp_path: Path, mode: ClassifierMode
) -> None:
    """A project can be switched between modes, so neither keeps the old name."""
    project, _ = _binary_project_with_predictions(tmp_path, "Walk")
    project.settings_manager.save_behavior("Run", {})
    project.settings_manager.save_project_file({"settings": {CLASSIFIER_MODE_KEY: mode.value}})
    _trained_multiclass(["Walk", "Run"]).save(project.classifier_dir / "_multiclass.h5")
    group_name = to_safe_name(MULTICLASS_PREDICTION_KEY)
    path = _write_prediction_group(
        project, "current", group_name, [MULTICLASS_NONE_BEHAVIOR, "Walk", "Run"]
    )

    project.rename_behavior("Walk", "Stroll")

    binary, multiclass = (project.classifier_dir / f for f in ("Stroll.h5", "_multiclass.h5"))
    assert set(project.classifier_dir.iterdir()) == {binary, multiclass}
    assert Classifier.from_file(binary).behavior_name == "Stroll"
    assert MultiClassClassifier.from_file(multiclass).behavior_names == ["Stroll", "Run"]
    with h5py.File(path, "r") as hf:
        assert set(hf["predictions"]) == {"Stroll", group_name}
        assert hf["predictions/Stroll"].attrs["classifier_hash"] == hash_file(binary)
        assert hf[f"predictions/{group_name}/class_names"].asstr()[1] == "Stroll"


@pytest.mark.parametrize(
    ("mode", "leftover", "renamed"),
    [
        (ClassifierMode.BINARY, "_multiclass.pickle", "_multiclass.pickle"),
        (ClassifierMode.MULTICLASS, "Walk.pickle", "Stroll.pickle"),
    ],
    ids=["binary", "multiclass"],
)
def test_rename_behavior_ignores_an_unreadable_classifier_of_the_other_mode(
    tmp_path: Path, mode: ClassifierMode, leftover: str, renamed: str
) -> None:
    """A classifier the project isn't using now doesn't stop a rename if it can't be loaded."""
    project = _make_project_with_mock_vm(tmp_path, {})
    project.settings_manager.save_project_file({"settings": {CLASSIFIER_MODE_KEY: mode.value}})
    project.settings_manager.save_behavior("Walk", {})
    (project.classifier_dir / leftover).write_bytes(b"not a classifier")

    project.rename_behavior("Walk", "Stroll")

    assert project.settings_manager.behavior_names == ["Stroll"]
    assert (project.classifier_dir / renamed).read_bytes() == b"not a classifier"


def test_rename_behavior_refused_by_the_multiclass_classifier_changes_nothing(
    tmp_path: Path,
) -> None:
    """A class the saved classifier still has (its behavior was archived) is refused first."""
    project, binary = _binary_project_with_predictions(tmp_path, "Walk")
    contents = binary.read_bytes()
    _trained_multiclass(["Walk", "Run"]).save(project.classifier_dir / "_multiclass.h5")
    path = project.project_paths.prediction_dir / "current.h5"

    with pytest.raises(ValueError, match=r"_multiclass\.h5 already has a class named 'Run'"):
        project.rename_behavior("Walk", "Run")

    assert project.settings_manager.behavior_names == ["Walk"]
    assert binary.read_bytes() == contents
    assert not (project.classifier_dir / "Run.h5").exists()
    with h5py.File(path, "r") as hf:
        assert list(hf["predictions"]) == ["Walk"]


@pytest.mark.parametrize("mode", list(ClassifierMode))
def test_rename_behavior_refuses_to_merge_two_classes_of_saved_predictions(
    tmp_path: Path, mode: ClassifierMode
) -> None:
    """An earlier classifier's predictions can still have a class for an archived behavior."""
    project = _make_project_with_mock_vm(tmp_path, {"video1.avi": None})
    project.settings_manager.save_project_file({"settings": {CLASSIFIER_MODE_KEY: mode.value}})
    for name in ("Jump", "Walk"):
        project.settings_manager.save_behavior(name, {})
    path = project.classifier_dir / "_multiclass.h5"
    _trained_multiclass(["Jump", "Walk"]).save(path)
    contents = path.read_bytes()
    group_name = to_safe_name(MULTICLASS_PREDICTION_KEY)
    class_names = [MULTICLASS_NONE_BEHAVIOR, "Run", "Walk"]
    predictions = _write_prediction_group(project, "video1", group_name, class_names)

    with pytest.raises(ValueError, match=r"1 video\(s\), such as video1\.avi, already have"):
        project.rename_behavior("Walk", "Run")

    assert sorted(project.settings_manager.behavior_names) == ["Jump", "Walk"]
    assert path.read_bytes() == contents
    with h5py.File(predictions, "r") as hf:
        assert list(hf[f"predictions/{group_name}/class_names"].asstr()) == class_names


def test_rename_behavior_can_be_run_again_after_an_interruption(tmp_path: Path) -> None:
    """The first run has renamed the classifier and some predictions, but not the project."""
    project = _make_project_with_mock_vm(tmp_path, {"a.avi": None, "b.avi": None})
    project.settings_manager.save_project_file(
        {"settings": {CLASSIFIER_MODE_KEY: ClassifierMode.MULTICLASS.value}}
    )
    for name in ("Walk", "Run"):
        project.settings_manager.save_behavior(name, {})
    _trained_multiclass(["Walk", "Run"]).save(project.classifier_dir / "_multiclass.h5")
    group_name = to_safe_name(MULTICLASS_PREDICTION_KEY)
    class_names = [MULTICLASS_NONE_BEHAVIOR, "Walk", "Run"]
    paths = [_write_prediction_group(project, v, group_name, class_names) for v in ("a", "b")]
    paths[1].chmod(0o444)
    with pytest.raises(OSError):
        project.rename_behavior("Walk", "Stroll")
    assert "Walk" in project.settings_manager.behavior_names

    paths[1].chmod(0o644)
    project.rename_behavior("Walk", "Stroll")

    assert sorted(project.settings_manager.behavior_names) == ["Run", "Stroll"]
    for path in paths:
        with h5py.File(path, "r") as hf:
            assert hf[f"predictions/{group_name}/class_names"].asstr()[1] == "Stroll"


@pytest.mark.parametrize("mode", list(ClassifierMode))
def test_rename_behavior_refuses_a_classifier_from_a_newer_feature_version(
    tmp_path: Path, mode: ClassifierMode
) -> None:
    """Unlike an older one it isn't outdated: the JABS that trained it can still use it."""
    project = _make_project_with_mock_vm(tmp_path, {})
    project.settings_manager.save_project_file({"settings": {CLASSIFIER_MODE_KEY: mode.value}})
    for name in ("Walk", "Run"):
        project.settings_manager.save_behavior(name, {})
    if mode == ClassifierMode.MULTICLASS:
        classifier, file_name = _trained_multiclass(["Walk", "Run"]), "_multiclass.h5"
    else:
        classifier, file_name = _trained_binary("Walk"), "Walk.h5"
    classifier._feature_version = FEATURE_VERSION + 1
    classifier.save(project.classifier_dir / file_name)

    with pytest.raises(ValueError, match=f"{file_name} can't be loaded here"):
        project.rename_behavior("Walk", "Stroll")

    assert sorted(project.settings_manager.behavior_names) == ["Run", "Walk"]
    assert [path.name for path in project.classifier_dir.iterdir()] == [file_name]


@pytest.mark.parametrize("mode", list(ClassifierMode))
def test_rename_behavior_with_a_multiclass_classifier_that_cannot_be_saved(
    tmp_path: Path, mode: ClassifierMode, caplog: pytest.LogCaptureFixture
) -> None:
    """It stops the rename only if the project is using it, and before anything is changed."""
    project = _make_project_with_mock_vm(tmp_path, {})
    project.settings_manager.save_project_file({"settings": {CLASSIFIER_MODE_KEY: mode.value}})
    for name in ("Walk", "Run"):
        project.settings_manager.save_behavior(name, {})
    path = project.classifier_dir / "_multiclass.h5"
    _trained_multiclass(["Walk", "Run"]).save(path)
    path.chmod(0o444)

    if mode == ClassifierMode.MULTICLASS:
        with pytest.raises(PermissionError):
            project.rename_behavior("Walk", "Stroll")
        assert sorted(project.settings_manager.behavior_names) == ["Run", "Walk"]
    else:
        project.rename_behavior("Walk", "Stroll")
        assert sorted(project.settings_manager.behavior_names) == ["Run", "Stroll"]
        assert "could not be saved" in caplog.text
    assert MultiClassClassifier.from_file(path).behavior_names == ["Walk", "Run"]


@pytest.mark.parametrize("mode", list(ClassifierMode))
def test_rename_behavior_with_a_name_too_long_for_a_file(
    tmp_path: Path, mode: ClassifierMode
) -> None:
    """It is refused as a new name before anything is changed, but can be renamed."""
    project = _make_project_with_mock_vm(tmp_path, {})
    project.settings_manager.save_project_file({"settings": {CLASSIFIER_MODE_KEY: mode.value}})
    # the limit is in bytes, and each of these characters takes three
    too_long = "\u6b69" * 90
    for name in ("Walk", too_long):
        project.settings_manager.save_behavior(name, {})
    path = project.classifier_dir / "_multiclass.h5"
    _trained_multiclass(["Walk", too_long]).save(path)

    with pytest.raises(ValueError, match="too long"):
        project.rename_behavior("Walk", f"{too_long}!")
    assert MultiClassClassifier.from_file(path).behavior_names == ["Walk", too_long]

    project.rename_behavior(too_long, "Run")
    assert sorted(project.settings_manager.behavior_names) == ["Run", "Walk"]
    assert MultiClassClassifier.from_file(path).behavior_names == ["Walk", "Run"]


@pytest.mark.parametrize("new_name", ["multiclass", "__multiclass__"])
def test_rename_behavior_refuses_the_multiclass_prediction_name(
    tmp_path: Path, new_name: str
) -> None:
    """The rename would replace every video's multi-class predictions."""
    project = _make_project_with_mock_vm(tmp_path, {"video1.avi": None})
    project.settings_manager.save_behavior("Walk", {})
    group_name = to_safe_name(MULTICLASS_PREDICTION_KEY)
    _write_prediction_group(project, "video1", "Walk")
    path = _write_prediction_group(project, "video1", group_name, made_for="multi-class")

    with pytest.raises(ValueError, match="multi-class predictions"):
        project.rename_behavior("Walk", new_name)

    with h5py.File(path, "r") as hf:
        assert hf[f"predictions/{group_name}"].attrs["made_for"] == "multi-class"
        assert "Walk" in hf["predictions"]


@pytest.mark.parametrize("mode", list(ClassifierMode))
def test_rename_behavior_named_like_the_multiclass_predictions_keeps_them(
    tmp_path: Path, mode: ClassifierMode
) -> None:
    """The multi-class predictions are not the behavior's own, so they are not moved."""
    project = _make_project_with_mock_vm(tmp_path, {"both.avi": None, "binary.avi": None})
    project.settings_manager.save_project_file({"settings": {CLASSIFIER_MODE_KEY: mode.value}})
    for name in ("multiclass", "Run"):
        project.settings_manager.save_behavior(name, {})
    group_name = to_safe_name(MULTICLASS_PREDICTION_KEY)
    shared = _write_prediction_group(
        project, "both", group_name, [MULTICLASS_NONE_BEHAVIOR, "multiclass", "Run"]
    )
    own = _write_prediction_group(project, "binary", group_name)

    project.rename_behavior("multiclass", "Walk")

    with h5py.File(shared, "r") as hf:
        assert list(hf["predictions"]) == [group_name]
        assert list(hf[f"predictions/{group_name}/class_names"].asstr()) == [
            MULTICLASS_NONE_BEHAVIOR,
            "Walk",
            "Run",
        ]
    # without class names they are the behavior's own binary predictions
    with h5py.File(own, "r") as hf:
        assert list(hf["predictions"]) == ["Walk"]


def test_rename_behavior_from_none_keeps_the_multiclass_background_class(tmp_path: Path) -> None:
    """A binary project can have a behavior "None", which is not the background class."""
    project = _make_project_with_mock_vm(tmp_path, {"video1.avi": None})
    project.settings_manager.save_behavior(MULTICLASS_NONE_BEHAVIOR, {})
    group_name = to_safe_name(MULTICLASS_PREDICTION_KEY)
    class_names = [MULTICLASS_NONE_BEHAVIOR, "Walk", "Run"]
    path = _write_prediction_group(project, "video1", group_name, class_names)
    _write_prediction_group(project, "video1", MULTICLASS_NONE_BEHAVIOR)

    project.rename_behavior(MULTICLASS_NONE_BEHAVIOR, "Rest")

    assert project.settings_manager.behavior_names == ["Rest"]
    with h5py.File(path, "r") as hf:
        assert set(hf["predictions"]) == {"Rest", group_name}
        assert list(hf[f"predictions/{group_name}/class_names"].asstr()) == class_names


@pytest.mark.parametrize("mode", list(ClassifierMode))
def test_rename_behavior_with_a_name_that_has_no_safe_name(
    tmp_path: Path, mode: ClassifierMode
) -> None:
    """It can be renamed, and doesn't stop other behaviors from being renamed."""
    project = _make_project_with_mock_vm(tmp_path, {"video1.avi": None})
    project.settings_manager.save_project_file({"settings": {CLASSIFIER_MODE_KEY: mode.value}})
    for name in ("???", "Run"):
        project.settings_manager.save_behavior(name, {})
    classifier_path = project.classifier_dir / "_multiclass.h5"
    _trained_multiclass(["???", "Run"]).save(classifier_path)

    project.rename_behavior("Run", "Jump")
    project.rename_behavior("???", "Walk")

    assert sorted(project.settings_manager.behavior_names) == ["Jump", "Walk"]
    assert MultiClassClassifier.from_file(classifier_path).behavior_names == ["Walk", "Jump"]


@pytest.mark.parametrize("mode", list(ClassifierMode))
def test_rename_behavior_to_a_name_with_the_same_file_names_keeps_them(
    tmp_path: Path, mode: ClassifierMode
) -> None:
    """Its classifier and predictions are already named for the new name."""
    project = _make_project_with_mock_vm(tmp_path, {"video1.avi": None})
    project.settings_manager.save_project_file({"settings": {CLASSIFIER_MODE_KEY: mode.value}})
    project.settings_manager.save_behavior("Walk", {})
    classifier_path = project.classifier_dir / "Walk.pickle"
    contents = _write_outdated(_trained_binary("Walk"), classifier_path)
    path = _write_prediction_group(project, "video1", "Walk", made_for="Walk")

    project.rename_behavior("Walk", "Walk!")

    assert project.settings_manager.behavior_names == ["Walk!"]
    assert classifier_path.read_bytes() == contents
    with h5py.File(path, "r") as hf:
        assert hf["predictions/Walk"].attrs["made_for"] == "Walk"


@pytest.mark.parametrize("new_name", ["Walk_fast", "walk fast", "Walk (fast)"])
def test_rename_behavior_refuses_the_file_names_of_another_behavior(
    tmp_path: Path, new_name: str
) -> None:
    """The rename would replace the other behavior's classifier and predictions."""
    project = _make_project_with_mock_vm(tmp_path, {"video1.avi": None})
    for name in ("Walk fast", "Run"):
        project.settings_manager.save_behavior(name, {})
        (project.classifier_dir / f"{to_safe_name(name)}.pickle").write_text(name)
        path = _write_prediction_group(project, "video1", to_safe_name(name), made_for=name)

    with pytest.raises(ValueError, match="same file names as the existing behavior Walk fast"):
        project.rename_behavior("Run", new_name)

    assert sorted(project.settings_manager.behavior_names) == ["Run", "Walk fast"]
    assert (project.classifier_dir / "Walk_fast.pickle").read_text() == "Walk fast"
    assert (project.classifier_dir / "Run.pickle").read_text() == "Run"
    with h5py.File(path, "r") as hf:
        assert hf["predictions/Walk_fast"].attrs["made_for"] == "Walk fast"


def test_rename_behavior_can_change_only_the_case_of_a_name(tmp_path: Path) -> None:
    """The behavior being renamed does not count as another one with the same file names."""
    project = _make_project_with_mock_vm(tmp_path, {})
    project.settings_manager.save_behavior("walk", {})
    project.rename_behavior("walk", "Walk")
    assert project.settings_manager.behavior_names == ["Walk"]


def test_rename_behavior_keeps_bouts_reviewed_in_bale(tmp_path: Path) -> None:
    """Bouts and videos reviewed under the old name are reviewed under the new one."""
    project = _make_project_with_mock_vm(tmp_path, {})
    project.settings_manager.save_behavior("Walk", {})
    ExaminedBoutStore(tmp_path).mark_video("video1.avi", "Walk")

    project.rename_behavior("Walk", "Stroll")

    assert ExaminedBoutStore(tmp_path).seen_videos_for_behavior("Stroll") == {"video1.avi"}


def test_rename_behavior_multiclass_rejects_reserved_none_name(tmp_path: Path) -> None:
    """In multi-class mode, renaming a behavior to the reserved "None" name is rejected.

    The guard lives at the project level so it fires even when no multi-class
    classifier has been trained/saved yet (the in-classifier validation would
    otherwise be skipped).
    """
    project = _make_project_with_mock_vm(tmp_path, {"video1.avi": None})
    project.settings_manager.save_project_file(
        {"settings": {CLASSIFIER_MODE_KEY: ClassifierMode.MULTICLASS.value}}
    )
    project.settings_manager.save_behavior("Walk", {})

    # No _multiclass.h5 exists, so the only protection is the project guard.
    with pytest.raises(ValueError, match="reserved"):
        project.rename_behavior("Walk", MULTICLASS_NONE_BEHAVIOR)

    # behavior list is unchanged and never gained the reserved name
    assert "Walk" in project.settings_manager.behavior_names
    assert MULTICLASS_NONE_BEHAVIOR not in project.settings_manager.behavior_names


def test_get_multiclass_labeled_features_aligns_labels_and_features(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Project multiclass feature collection concatenates aligned labels_by_behavior arrays."""
    project = Project(
        tmp_path,
        enable_video_check=False,
        enable_session_tracker=False,
        validate_project_dir=False,
    )
    project.settings_manager.save_behavior("Walk", {"window_size": 3})
    project.settings_manager.save_behavior("Run", {"window_size": 3})

    mock_vm = MagicMock()
    mock_vm.videos = ["video_a.avi", "video_b.avi"]
    mock_vm.video_path.side_effect = lambda v: tmp_path / v
    mock_vm.get_cached_pose_path.side_effect = lambda v: tmp_path / v.replace(
        ".avi", "_pose_est_v6.h5"
    )
    project._video_manager = mock_vm

    jobs_seen: list[dict] = []

    def _fake_collect(job: dict) -> dict:
        jobs_seen.append(job)
        if job["video"] == "video_a.avi":
            return {
                "per_frame": [pd.DataFrame({"f": [1.0, 2.0]})],
                "window": [pd.DataFrame({"w": [10.0, 20.0]})],
                "labels": [np.array([1, 1], dtype=np.int8)],
                "labels_by_behavior": [
                    {
                        MULTICLASS_NONE_BEHAVIOR: np.array([TrackLabels.Label.BEHAVIOR, 0]),
                        "Walk": np.array([0, TrackLabels.Label.BEHAVIOR]),
                        "Run": np.array([0, 0]),
                    }
                ],
                "group_keys": [("video_a.avi", 0)],
            }
        return {
            "per_frame": [pd.DataFrame({"f": [3.0]})],
            "window": [pd.DataFrame({"w": [30.0]})],
            "labels": [np.array([1], dtype=np.int8)],
            "labels_by_behavior": [
                {
                    MULTICLASS_NONE_BEHAVIOR: np.array([0]),
                    "Walk": np.array([0]),
                    "Run": np.array([TrackLabels.Label.BEHAVIOR]),
                }
            ],
            "group_keys": [("video_b.avi", 1)],
        }

    monkeypatch.setattr("jabs.project.project.collect_multiclass_labeled_features", _fake_collect)

    progress_calls = {"count": 0}
    features, group_mapping = project.get_multiclass_labeled_features(
        progress_callable=lambda: progress_calls.__setitem__("count", progress_calls["count"] + 1)
    )

    assert progress_calls["count"] == 2
    assert all(job["behavior_names"] == ["Walk", "Run"] for job in jobs_seen)

    assert features["per_frame"].shape[0] == 3
    assert features["window"].shape[0] == 3
    assert features["groups"].shape[0] == 3

    assert np.array_equal(
        features["labels_by_behavior"][MULTICLASS_NONE_BEHAVIOR],
        np.array([TrackLabels.Label.BEHAVIOR, 0, 0]),
    )
    assert np.array_equal(
        features["labels_by_behavior"]["Walk"],
        np.array([0, TrackLabels.Label.BEHAVIOR, 0]),
    )
    assert np.array_equal(
        features["labels_by_behavior"]["Run"],
        np.array([0, 0, TrackLabels.Label.BEHAVIOR]),
    )
    assert {(entry["video"], entry["identity"]) for entry in group_mapping.values()} == {
        ("video_a.avi", 0),
        ("video_b.avi", 1),
    }


def test_get_multiclass_labeled_features_fills_missing_behavior_keys(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Missing behavior label keys are filled with NONE arrays aligned to feature rows."""
    project = Project(
        tmp_path,
        enable_video_check=False,
        enable_session_tracker=False,
        validate_project_dir=False,
    )
    project.settings_manager.save_behavior("Walk", {"window_size": 3})
    project.settings_manager.save_behavior("Run", {"window_size": 3})

    mock_vm = MagicMock()
    mock_vm.videos = ["video_a.avi"]
    mock_vm.video_path.side_effect = lambda v: tmp_path / v
    mock_vm.get_cached_pose_path.side_effect = lambda v: tmp_path / v.replace(
        ".avi", "_pose_est_v6.h5"
    )
    project._video_manager = mock_vm

    def _fake_collect(_job: dict) -> dict:
        return {
            "per_frame": [pd.DataFrame({"f": [1.0, 2.0]})],
            "window": [pd.DataFrame({"w": [10.0, 20.0]})],
            "labels": [np.array([1, 1], dtype=np.int8)],
            "labels_by_behavior": [
                {
                    MULTICLASS_NONE_BEHAVIOR: np.array([TrackLabels.Label.BEHAVIOR, 0]),
                    "Walk": np.array([0, TrackLabels.Label.BEHAVIOR]),
                    # "Run" intentionally omitted
                }
            ],
            "group_keys": [("video_a.avi", 0)],
        }

    monkeypatch.setattr("jabs.project.project.collect_multiclass_labeled_features", _fake_collect)

    features, _ = project.get_multiclass_labeled_features()

    assert features["per_frame"].shape[0] == 2
    assert "Run" in features["labels_by_behavior"]
    np.testing.assert_array_equal(
        features["labels_by_behavior"]["Run"],
        np.full(2, TrackLabels.Label.NONE, dtype=np.int8),
    )


# ---------------------------------------------------------------------------
# load_counts
# ---------------------------------------------------------------------------


def _write_annotations(project: Project, video: str, data: dict) -> None:
    """Write a raw annotation dict to the project's annotation directory."""
    path = project.project_paths.annotations_dir / Path(video).with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f)


def test_load_counts_keys_identities_by_int(tmp_path: Path) -> None:
    """Identities are returned as ints, with fragmented and unfragmented counts."""
    project = _bare_project(tmp_path)
    _write_annotations(
        project,
        "video_a.avi",
        {
            "file": "video_a.avi",
            "num_frames": 100,
            "labels": {"0": {"Walk": [{"start": 0, "end": 4, "present": True}]}},
            "unfragmented_labels": {"0": {"Walk": [{"start": 0, "end": 9, "present": True}]}},
        },
    )

    counts = project.load_counts("video_a.avi", "Walk")

    assert counts[0]["fragmented_frame_counts"] == (5, 0)
    assert counts[0]["fragmented_bout_counts"] == (1, 0)
    assert counts[0]["unfragmented_frame_counts"] == (10, 0)
    assert counts[0]["unfragmented_bout_counts"] == (1, 0)


def test_load_counts_identity_missing_from_one_section(tmp_path: Path) -> None:
    """An identity present in only one label section counts as zero in the other."""
    project = _bare_project(tmp_path)
    _write_annotations(
        project,
        "video_a.avi",
        {
            "file": "video_a.avi",
            "num_frames": 100,
            # identity "1" has unfragmented labels only (all of its labeled frames
            # fall on frames where the identity is not tracked)
            "labels": {"0": {"Walk": [{"start": 0, "end": 4, "present": True}]}},
            "unfragmented_labels": {
                "0": {"Walk": [{"start": 0, "end": 4, "present": True}]},
                "1": {"Walk": [{"start": 20, "end": 24, "present": True}]},
            },
        },
    )

    counts = project.load_counts("video_a.avi", "Walk")

    assert counts[1]["fragmented_frame_counts"] == (0, 0)
    assert counts[1]["fragmented_bout_counts"] == (0, 0)
    assert counts[1]["unfragmented_frame_counts"] == (5, 0)
    assert counts[1]["unfragmented_bout_counts"] == (1, 0)


# ---------------------------------------------------------------------------
# archive_behavior
# ---------------------------------------------------------------------------


def _pose_mock_with_mask(num_frames: int, untracked: slice | None = None) -> MagicMock:
    """Return a pose stub whose identity mask hides ``untracked`` frames.

    Hiding frames makes the ``labels`` and ``unfragmented_labels`` sections of a
    serialized VideoLabels differ, so tests can tell them apart.
    """
    mask = np.ones(num_frames, dtype=np.uint8)
    if untracked is not None:
        mask[untracked] = 0
    pose = MagicMock()
    pose.identity_mask.return_value = mask
    pose.external_identities = None
    return pose


def _project_for_archive(
    tmp_path: Path, video: str, labels: VideoLabels, pose: MagicMock
) -> Project:
    """Return a project whose single video resolves to ``labels`` and ``pose``."""
    project = _bare_project(tmp_path)
    mock_vm = MagicMock()
    mock_vm.videos = [video]
    mock_vm.video_path.side_effect = lambda v: tmp_path / v
    mock_vm.load_video_labels.side_effect = lambda v, pose=None: labels
    project.annotation_store.save_document(video, labels.as_dict(None))
    project._video_manager = mock_vm
    project.load_pose_est = MagicMock(return_value=pose)
    project.save_annotations = MagicMock()
    return project


def _read_archive(project: Project, safe_behavior: str) -> dict:
    """Return the contents of the single archive file written for a behavior."""
    archives = list(project.project_paths.archive_dir.glob(f"{safe_behavior}_*.json.gz"))
    assert len(archives) == 1
    with gzip.open(archives[0], "rt") as f:
        return json.load(f)


def test_archive_behavior_keys_archive_by_behavior_name(tmp_path: Path) -> None:
    """The archive is keyed by the behavior name as given, not by its safe name.

    A behavior whose safe name differs from its name (spaces become underscores)
    is the case where a mismatch between the key written and the key looked up
    would go unnoticed.
    """
    behavior = "Walking Fast"
    labels = VideoLabels("video1.avi", 100)
    labels.get_track_labels("0", behavior).label_behavior(10, 20)
    pose = _pose_mock_with_mask(100)
    project = _project_for_archive(tmp_path, "video1.avi", labels, pose)

    project.archive_behavior(behavior)

    archive = _read_archive(project, "Walking_Fast")
    assert list(archive) == ["video1.avi"]
    assert archive["video1.avi"]["num_frames"] == 100
    for section in ("labels", "unfragmented_labels"):
        assert list(archive["video1.avi"][section]) == [behavior]
        assert archive["video1.avi"][section][behavior] == {
            "0": [{"start": 10, "end": 20, "present": True}]
        }


@pytest.mark.parametrize("locked", [False, True], ids=["removable", "unreadable-file"])
def test_archive_behavior_removes_its_predictions(
    tmp_path: Path, locked: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """They would otherwise come back as those of a later behavior with the same name.

    A prediction file that can't be changed is logged, because the labels are archived by
    then and the behavior still has to be removed.
    """
    labels = VideoLabels("video1.avi", 100)
    labels.get_track_labels("0", "Walk").label_behavior(10, 20)
    project = _project_for_archive(tmp_path, "video1.avi", labels, _pose_mock_with_mask(100))
    project.settings_manager.save_behavior("Walk", {})
    path = _write_prediction_group(project, "video1", "Walk")
    _write_prediction_group(project, "video1", "Run")
    if locked:
        path.write_bytes(b"not an HDF5 file")

    project.archive_behavior("Walk")

    assert "Walk" not in project.settings_manager.behavior_names
    if locked:
        assert "Unable to remove the predictions" in caplog.text
    else:
        with h5py.File(path, "r") as hf:
            assert list(hf["predictions"]) == ["Run"]


def test_archive_behavior_keeps_the_multiclass_predictions(tmp_path: Path) -> None:
    """A behavior with the multi-class predictions' name does not remove them."""
    labels = VideoLabels("video1.avi", 100)
    labels.get_track_labels("0", "multiclass").label_behavior(10, 20)
    project = _project_for_archive(tmp_path, "video1.avi", labels, _pose_mock_with_mask(100))
    project.settings_manager.save_behavior("multiclass", {})
    group_name = to_safe_name(MULTICLASS_PREDICTION_KEY)
    path = _write_prediction_group(project, "video1", group_name)

    project.archive_behavior("multiclass")

    with h5py.File(path, "r") as hf:
        assert list(hf["predictions"]) == [group_name]


def _multiclass_project_for_archive(
    tmp_path: Path, class_names: list[str]
) -> tuple[Project, Path]:
    """Return a multi-class project with labels for "Run", and its prediction file.

    The predictions have the given classes and the background class.
    """
    labels = VideoLabels("video1.avi", 100)
    labels.get_track_labels("0", "Run").label_behavior(10, 20)
    project = _project_for_archive(tmp_path, "video1.avi", labels, _pose_mock_with_mask(100))
    project.settings_manager.save_project_file(
        {"settings": {CLASSIFIER_MODE_KEY: ClassifierMode.MULTICLASS.value}}
    )
    for name in ("Jump", "Run", "Walk"):
        project.settings_manager.save_behavior(name, {})
    group_name = to_safe_name(MULTICLASS_PREDICTION_KEY)
    names = [MULTICLASS_NONE_BEHAVIOR, *class_names]
    return project, _write_prediction_group(project, "video1", group_name, names)


def _prediction_classes(path: Path) -> list[str]:
    """Return the class names of a video's multi-class predictions."""
    with h5py.File(path, "r") as hf:
        group_name = to_safe_name(MULTICLASS_PREDICTION_KEY)
        return list(hf[f"predictions/{group_name}/class_names"].asstr())


@pytest.mark.parametrize("mode", list(ClassifierMode))
@pytest.mark.parametrize("suffix", [".h5", ".pickle"])
def test_archive_behavior_retires_its_multiclass_class(
    tmp_path: Path, mode: ClassifierMode, suffix: str
) -> None:
    """A later behavior with the same name must not get the archived one's model."""
    classes = ["Jump", "Run", "Walk"]
    project, predictions = _multiclass_project_for_archive(tmp_path, classes)
    project.settings_manager.save_project_file({"settings": {CLASSIFIER_MODE_KEY: mode.value}})
    path = project.classifier_dir / f"_multiclass{suffix}"
    if suffix == ".h5":
        _trained_multiclass(classes).save(path)
    else:
        joblib.dump(_trained_multiclass(classes), path)
    contents = path.read_bytes()

    project.archive_behavior("Run")

    assert not path.exists()
    (archived,) = project.project_paths.archive_dir.glob(f"_multiclass_*{suffix}")
    assert archived.read_bytes() == contents
    none, jump, run, walk = _prediction_classes(predictions)
    assert (none, jump, walk) == (MULTICLASS_NONE_BEHAVIOR, "Jump", "Walk")
    assert run.startswith("Run (archived ")

    # neither is found again under the name, however the new behavior got it
    project._video_manager.load_annotations.side_effect = lambda v: None
    project.settings_manager.save_behavior("Sprint", {})
    project.rename_behavior("Sprint", "Run")
    assert "Run" not in _prediction_classes(predictions)
    assert not path.exists()


def test_archive_behavior_moves_a_multiclass_classifier_that_cannot_be_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its class names can be read without the model, which another computer may load."""
    project, _ = _multiclass_project_for_archive(tmp_path, ["Jump", "Run", "Walk"])
    path = project.classifier_dir / "_multiclass.h5"
    _trained_multiclass(["Jump", "Run", "Walk"]).save(path)
    monkeypatch.setattr(
        MultiClassClassifier, "from_file", MagicMock(side_effect=ValueError("no catboost"))
    )

    project.archive_behavior("Run")

    assert not path.exists()
    assert list(project.project_paths.archive_dir.glob("_multiclass_*.h5"))


def test_archive_behavior_keeps_a_multiclass_classifier_without_it(tmp_path: Path) -> None:
    """The behavior was added after training, so the classifier fits the project again."""
    project, predictions = _multiclass_project_for_archive(tmp_path, ["Jump", "Walk"])
    path = project.classifier_dir / "_multiclass.h5"
    _trained_multiclass(["Jump", "Walk"]).save(path)

    project.archive_behavior("Run")

    assert path.exists()
    assert _prediction_classes(predictions) == [MULTICLASS_NONE_BEHAVIOR, "Jump", "Walk"]


def test_archive_behavior_with_an_unreadable_multiclass_classifier(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Its classes are unknown, so it is left alone, and the behavior is still archived."""
    project, _ = _multiclass_project_for_archive(tmp_path, ["Jump", "Run", "Walk"])
    path = project.classifier_dir / "_multiclass.pickle"
    path.write_bytes(b"trained elsewhere")

    project.archive_behavior("Run")

    assert path.read_bytes() == b"trained elsewhere"
    assert "may have a class for 'Run'" in caplog.text
    assert "Run" not in project.settings_manager.behavior_names


@pytest.mark.parametrize("retrained_with_it", [True, False], ids=["newest-has-it", "older-has-it"])
def test_archive_behavior_never_brings_back_a_superseded_classifier(
    tmp_path: Path, retrained_with_it: bool
) -> None:
    """An earlier release can have left a newer pickle beside the saved classifier."""
    project, _ = _multiclass_project_for_archive(tmp_path, ["Jump", "Run", "Walk"])
    older = project.classifier_dir / "_multiclass.h5"
    newest = project.classifier_dir / "_multiclass.pickle"
    with_it, without_it = ["Jump", "Run", "Walk"], ["Jump", "Walk"]
    _trained_multiclass(without_it if retrained_with_it else with_it).save(older)
    joblib.dump(_trained_multiclass(with_it if retrained_with_it else without_it), newest)
    os.utime(older, (100, 100))
    os.utime(newest, (200, 200))

    project.archive_behavior("Run")

    assert not older.exists()
    assert newest.exists() != retrained_with_it


@pytest.mark.parametrize("problem", ["damaged", "disk-full"])
def test_archive_behavior_when_predictions_cannot_be_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The behavior is still archived, and the other behaviors' predictions stay readable."""
    classes = ["Jump", "Run", "Walk"]
    project, predictions = _multiclass_project_for_archive(tmp_path, classes)
    if problem == "damaged":
        with h5py.File(predictions, "r+") as hf:
            group = hf[f"predictions/{to_safe_name(MULTICLASS_PREDICTION_KEY)}"]
            del group["class_names"]
            group.create_group("class_names")
    else:
        full = MagicMock(side_effect=OSError(28, "No space left on device"))
        monkeypatch.setattr(h5py.Group, "create_dataset", full)

    project.archive_behavior("Run")

    assert "Run" not in project.settings_manager.behavior_names
    assert "Unable to remove the predictions" in caplog.text
    if problem == "disk-full":
        assert _prediction_classes(predictions) == [MULTICLASS_NONE_BEHAVIOR, *classes]


def test_archive_behavior_named_none_keeps_the_background_class(tmp_path: Path) -> None:
    """A binary project can have a behavior "None", which is not the background class."""
    project, predictions = _multiclass_project_for_archive(tmp_path, ["Jump", "Walk"])
    project.settings_manager.save_project_file(
        {"settings": {CLASSIFIER_MODE_KEY: ClassifierMode.BINARY.value}}
    )
    project.settings_manager.save_behavior(MULTICLASS_NONE_BEHAVIOR, {})
    path = project.classifier_dir / "_multiclass.h5"
    _trained_multiclass(["Jump", "Walk"]).save(path)

    project.archive_behavior(MULTICLASS_NONE_BEHAVIOR)

    assert path.exists()
    assert _prediction_classes(predictions) == [MULTICLASS_NONE_BEHAVIOR, "Jump", "Walk"]


@pytest.mark.parametrize(
    ("other", "groups_left"),
    [("Walk fast", ["Walk_fast"]), ("walk_fast", ["walk_fast"])],
    ids=["same-file-name", "differs-in-case"],
)
def test_archive_behavior_keeps_the_files_of_another_behavior(
    tmp_path: Path, other: str, groups_left: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    """Names that share a file name share a classifier, and predictions if the case matches.

    Names that differ only in case have separate classifiers on a case-sensitive file system.
    """
    labels = VideoLabels("video1.avi", 100)
    labels.get_track_labels("0", "Walk_fast").label_behavior(10, 20)
    project = _project_for_archive(tmp_path, "video1.avi", labels, _pose_mock_with_mask(100))
    for name in (other, "Walk_fast", "???"):
        project.settings_manager.save_behavior(name, {})
    for group_name in {to_safe_name(other), "Walk_fast"}:
        path = _write_prediction_group(project, "video1", group_name)
    classifier_path = project.classifier_dir / "Walk_fast.h5"
    classifier_path.write_text("classifier")
    shared = (project.classifier_dir / f"{to_safe_name(other)}.h5").exists()

    project.archive_behavior("Walk_fast")

    assert sorted(project.settings_manager.behavior_names) == sorted([other, "???"])
    assert classifier_path.exists() == shared
    with h5py.File(path, "r") as hf:
        assert list(hf["predictions"]) == groups_left
    assert (f"{other!r} uses them too" in caplog.text) == shared


def test_archive_behavior_archives_both_label_sections(tmp_path: Path) -> None:
    """Masked (``labels``) and unmasked (``unfragmented_labels``) blocks are both archived."""
    labels = VideoLabels("video1.avi", 100)
    labels.get_track_labels("0", "Walk").label_behavior(10, 20)
    # frames 15-20 have no pose data for this identity, so the masked section
    # only keeps frames 10-14
    pose = _pose_mock_with_mask(100, untracked=slice(15, 21))
    project = _project_for_archive(tmp_path, "video1.avi", labels, pose)

    project.archive_behavior("Walk")

    archive = _read_archive(project, "Walk")["video1.avi"]
    assert archive["labels"]["Walk"] == {"0": [{"start": 10, "end": 14, "present": True}]}
    assert archive["unfragmented_labels"]["Walk"] == {
        "0": [{"start": 10, "end": 20, "present": True}]
    }


def test_archive_behavior_records_video_with_no_labels_for_behavior(tmp_path: Path) -> None:
    """A video with labels for other behaviors gets an empty entry for the archived one."""
    labels = VideoLabels("video1.avi", 100)
    labels.get_track_labels("0", "Grooming").label_behavior(30, 40)
    pose = _pose_mock_with_mask(100)
    project = _project_for_archive(tmp_path, "video1.avi", labels, pose)

    project.archive_behavior("Walk")

    archive = _read_archive(project, "Walk")["video1.avi"]
    assert archive["labels"] == {"Walk": {}}
    assert archive["unfragmented_labels"] == {"Walk": {}}


def test_archive_behavior_removes_only_archived_behavior_from_annotations(tmp_path: Path) -> None:
    """The re-saved annotations drop the archived behavior and keep the others."""
    labels = VideoLabels("video1.avi", 100)
    labels.get_track_labels("0", "Walk").label_behavior(10, 20)
    labels.get_track_labels("0", "Grooming").label_behavior(30, 40)
    pose = _pose_mock_with_mask(100)
    project = _project_for_archive(tmp_path, "video1.avi", labels, pose)

    project.archive_behavior("Walk")

    saved = project.annotation_store.load_document("video1.avi").content
    assert list(saved["unfragmented_labels"]["0"]) == ["Grooming"]
    assert list(saved["labels"]["0"]) == ["Grooming"]


def _mixed_pose_version_project(tmp_path: Path) -> Project:
    """Build a two-video project: a v3 pose file and a v6 pose file.

    The v3 file has no ``cm_per_pixel`` scale and no static objects; the v6 file
    has both, so the project's capabilities are held back by the v3 video.
    """
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    test_data_dir = Path(__file__).parent.parent / "data"

    (project_dir / "video1.avi").touch()
    (project_dir / "video2.avi").touch()
    shutil.copy(test_data_dir / "sample_pose_est_v3.h5", project_dir / "video1_pose_est_v3.h5")
    shutil.copy(test_data_dir / "sample_pose_est_v6.h5", project_dir / "video2_pose_est_v6.h5")

    return Project(project_dir, enable_session_tracker=False)


def test_refresh_feature_manager_recomputes_capabilities(tmp_path: Path) -> None:
    """Removing the video that limited the project promotes its feature support."""
    project = _mixed_pose_version_project(tmp_path)

    # the v3 video holds every capability back
    assert project.feature_manager.capabilities == frozenset({PoseCapability.SOCIAL})
    assert not project.feature_manager.can_use_segmentation_features
    assert not project.feature_manager.is_cm_unit
    assert project.feature_manager.static_objects == set()

    project.video_manager.remove_video("video1.avi")
    project.refresh_feature_manager()

    assert project.feature_manager.capabilities == frozenset(
        {PoseCapability.SOCIAL, PoseCapability.SEGMENTATION}
    )
    assert project.feature_manager.can_use_segmentation_features
    assert project.feature_manager.can_use_social_features
    assert project.feature_manager.is_cm_unit
    assert project.feature_manager.static_objects == {"corners"}


def test_refresh_feature_manager_matches_reopening_the_project(tmp_path: Path) -> None:
    """The refreshed capabilities are the ones a fresh load of the project reports."""
    project = _mixed_pose_version_project(tmp_path)
    project_dir = project.project_paths.project_dir

    # delete the v3 video's files the way the GUI prune action does, then refresh
    (project_dir / "video1.avi").unlink()
    (project_dir / "video1_pose_est_v3.h5").unlink()
    project.video_manager.remove_video("video1.avi")
    project.refresh_feature_manager()

    reopened = Project(project_dir, enable_session_tracker=False)

    assert project.feature_manager.capabilities == reopened.feature_manager.capabilities
    assert project.feature_manager.static_objects == reopened.feature_manager.static_objects
    assert project.feature_manager.is_cm_unit == reopened.feature_manager.is_cm_unit
    assert (
        project.feature_manager.can_use_segmentation_features
        == reopened.feature_manager.can_use_segmentation_features
    )
    assert project.feature_manager.extended_features == reopened.feature_manager.extended_features
    assert project.get_project_defaults() == reopened.get_project_defaults()


@pytest.mark.parametrize(
    ("distance_unit", "expected"),
    [(ProjectDistanceUnit.CM, True), (ProjectDistanceUnit.PIXEL, False)],
    ids=["cm", "pixel"],
)
def test_settings_by_capabilities_cm_units_is_bool(
    distance_unit: ProjectDistanceUnit, expected: bool
) -> None:
    """The defaults store cm_units as a bool, the same type the GUI writes."""
    cm_units = Project.settings_by_capabilities(frozenset(), distance_unit=distance_unit)[
        "cm_units"
    ]

    assert type(cm_units) is bool
    assert cm_units is expected


def test_refresh_feature_manager_persists_updated_defaults(tmp_path: Path) -> None:
    """The per-behavior defaults written to project.json follow the new video set."""
    project = _mixed_pose_version_project(tmp_path)
    project_file = project.project_paths.project_file

    defaults_before = json.loads(project_file.read_text())["defaults"]
    assert defaults_before["segmentation"] is False
    assert defaults_before["static_objects"]["corners"] is False

    project.video_manager.remove_video("video1.avi")
    project.refresh_feature_manager()

    defaults_after = json.loads(project_file.read_text())["defaults"]
    assert defaults_after["segmentation"] is True
    assert defaults_after["static_objects"]["corners"] is True
    assert defaults_after["cm_units"] is True


def test_refresh_feature_manager_reads_no_pose_files(tmp_path: Path) -> None:
    """The rebuild reuses the retained scan results rather than re-reading pose files.

    Every pose file is deleted before the refresh: it still produces the right
    capabilities, which it could not do if it opened them.
    """
    project = _mixed_pose_version_project(tmp_path)
    project_dir = project.project_paths.project_dir

    project.video_manager.remove_video("video1.avi")
    (project_dir / "video1_pose_est_v3.h5").unlink()
    (project_dir / "video2_pose_est_v6.h5").unlink()

    project.refresh_feature_manager()

    assert project.feature_manager.capabilities == frozenset(
        {PoseCapability.SOCIAL, PoseCapability.SEGMENTATION}
    )
    assert project.feature_manager.is_cm_unit
    assert project.feature_manager.static_objects == {"corners"}


@pytest.mark.parametrize(
    ("capabilities", "social", "segmentation"),
    [
        (frozenset(), False, False),
        (frozenset({PoseCapability.SOCIAL}), True, False),
        (frozenset({PoseCapability.SEGMENTATION}), False, True),
        (
            frozenset(
                {
                    PoseCapability.SOCIAL,
                    PoseCapability.SEGMENTATION,
                    PoseCapability.BOUNDING_BOXES,
                }
            ),
            True,
            True,
        ),
    ],
    ids=["none", "social", "segmentation", "all"],
)
def test_settings_by_capabilities_follow_capabilities(
    capabilities: frozenset[PoseCapability], social: bool, segmentation: bool
) -> None:
    """Social and segmentation defaults are on exactly when the capability is present."""
    settings = Project.settings_by_capabilities(capabilities)

    assert settings["social"] is social
    assert settings["segmentation"] is segmentation


def test_settings_by_capabilities_single_mouse_turns_social_off() -> None:
    """A single-mouse project defaults social features off even when the format supports them."""
    capabilities = frozenset({PoseCapability.SOCIAL, PoseCapability.SEGMENTATION})

    settings = Project.settings_by_capabilities(capabilities, single_mouse=True)

    assert settings["social"] is False
    assert settings["segmentation"] is True


def test_project_defaults_use_the_single_mouse_flag() -> None:
    """get_project_defaults passes the feature manager's single-mouse flag through."""
    project = Project.__new__(Project)
    project._feature_manager = MagicMock(
        capabilities=frozenset({PoseCapability.SOCIAL}),
        static_objects=set(),
        distance_unit=ProjectDistanceUnit.PIXEL,
        single_mouse=True,
    )

    assert project.get_project_defaults()["social"] is False

    project._feature_manager.single_mouse = False
    assert project.get_project_defaults()["social"] is True


def test_settings_by_capabilities_static_objects_by_name() -> None:
    """A static object default is on when the object is present, whatever the capabilities."""
    settings = Project.settings_by_capabilities(frozenset(), {"lixit"})

    assert settings["static_objects"]["lixit"] is True
    assert settings["static_objects"]["corners"] is False


def _single_and_multi_identity_project(tmp_path: Path, include_single: bool = True) -> Project:
    """Build a project from a unified multi-identity file and a legacy single-identity one.

    ``video1`` has a unified ``*_pose.h5`` converted from the v6 sample (four
    identities, segmentation, corners, a cm scale). ``video2`` has the legacy v2
    sample, a single mouse with no segmentation.
    """
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    test_data_dir = Path(__file__).parent.parent / "data"

    legacy = tmp_path / "src" / "video1_pose_est_v6.h5"
    legacy.parent.mkdir()
    shutil.copyfile(test_data_dir / "sample_pose_est_v6.h5", legacy)
    converted = ensure_converted(legacy, hash_file(legacy), tmp_path / "cache")
    (project_dir / "video1.avi").touch()
    shutil.copyfile(converted, project_dir / "video1_pose.h5")

    if include_single:
        (project_dir / "video2.avi").touch()
        shutil.copyfile(
            test_data_dir / "sample_pose_est_v2.h5", project_dir / "video2_pose_est_v2.h5"
        )

    return Project(project_dir, enable_session_tracker=False)


def test_mixed_identity_project_settings_follow_capability_intersection(
    tmp_path: Path,
) -> None:
    """A single-identity video removes SOCIAL from the whole project and its defaults.

    The legacy pose version of the single-identity video does not matter: the
    project's capabilities are the intersection over every usable video.
    """
    project = _single_and_multi_identity_project(tmp_path)

    assert project.unusable_videos == {}
    assert project.feature_manager.capabilities == frozenset()
    assert not project.feature_manager.can_use_social_features
    defaults = project.get_project_defaults()
    assert defaults["social"] is False
    assert defaults["segmentation"] is False


def test_multi_identity_project_alone_has_social(tmp_path: Path) -> None:
    """Without the single-identity video, the unified file alone gives SOCIAL."""
    project = _single_and_multi_identity_project(tmp_path, include_single=False)

    assert project.feature_manager.capabilities == frozenset(
        {PoseCapability.SOCIAL, PoseCapability.SEGMENTATION}
    )
    defaults = project.get_project_defaults()
    assert defaults["social"] is True
    assert defaults["segmentation"] is True
