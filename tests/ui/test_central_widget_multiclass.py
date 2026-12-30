"""Focused tests for CentralWidget multiclass prediction decomposition helpers."""

from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
import pytest

from jabs.classifier import MultiClassClassifier
from jabs.core.enums import ClassifierMode

try:
    from jabs.ui.main_window.central_widget import CentralWidget

    SKIP_UI_TESTS = False
    SKIP_REASON = None
except ImportError as e:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {e}"

pytestmark = pytest.mark.skipif(
    SKIP_UI_TESTS,
    reason=SKIP_REASON if SKIP_UI_TESTS else "",
)


def test_decompose_multiclass_prediction_rows() -> None:
    """Class-index predictions are decomposed to 0/1/2 rows per class."""
    predicted_class = np.array([-1, 0, 2, 1], dtype=np.int8)
    probabilities = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.8, 0.1, 0.1],
            [0.1, 0.2, 0.7],
            [0.2, 0.6, 0.2],
        ],
        dtype=np.float32,
    )

    per_class_preds, per_class_probs = CentralWidget._decompose_multiclass_prediction_rows(
        predicted_class,
        probabilities,
    )

    assert len(per_class_preds) == 3
    assert len(per_class_probs) == 3

    np.testing.assert_array_equal(per_class_preds[0], np.array([0, 2, 1, 1], dtype=np.int16))
    np.testing.assert_array_equal(per_class_preds[1], np.array([0, 1, 1, 2], dtype=np.int16))
    np.testing.assert_array_equal(per_class_preds[2], np.array([0, 1, 2, 1], dtype=np.int16))
    np.testing.assert_array_equal(per_class_probs[0], probabilities[:, 0])
    np.testing.assert_array_equal(per_class_probs[1], probabilities[:, 1])
    np.testing.assert_array_equal(per_class_probs[2], probabilities[:, 2])


def test_decompose_multiclass_prediction_rows_shape_checks() -> None:
    """Invalid shapes raise clear ValueError messages."""
    with pytest.raises(ValueError, match="predicted_class must be 1-D"):
        CentralWidget._decompose_multiclass_prediction_rows(
            np.zeros((2, 2), dtype=np.int8),
            np.zeros((2, 3), dtype=np.float32),
        )

    with pytest.raises(ValueError, match="probabilities must be 2-D"):
        CentralWidget._decompose_multiclass_prediction_rows(
            np.zeros(2, dtype=np.int8),
            np.zeros(2, dtype=np.float32),
        )

    with pytest.raises(ValueError, match="frame length mismatch"):
        CentralWidget._decompose_multiclass_prediction_rows(
            np.zeros(3, dtype=np.int8),
            np.zeros((2, 3), dtype=np.float32),
        )


@pytest.mark.parametrize(
    ("predictions", "probabilities"),
    [
        (
            np.array([0, 1, 2, 0], dtype=np.int8),
            np.array([0.1, 0.7, 0.2, 0.0], dtype=np.float32),
        ),
        (
            np.array([0, 1, 2], dtype=np.int8),
            np.array([[0.1, 0.7, 0.2]] * 3, dtype=np.float32),
        ),
    ],
    ids=["invalid-shape", "frame-mismatch"],
)
def test_get_multiclass_prediction_rows_falls_back_on_bad_saved_predictions(
    predictions: npt.NDArray[np.int8], probabilities: npt.NDArray[np.float32]
) -> None:
    """Invalid shapes or mismatched frame lengths in saved predictions fall back to empty rows.

    The invalid-shape case has 1-D probabilities where a 2-D matrix is expected; the
    frame-mismatch case has three frames of predictions for a four-frame video.
    """
    dummy = SimpleNamespace(
        _pose_est=SimpleNamespace(num_identities=1),
        _player_widget=SimpleNamespace(num_frames=4),
        _controls=SimpleNamespace(behaviors=["Walk", "Run"]),
        _multiclass_class_names=["None", "Walk", "Run"],
        _predictions={0: predictions},
        _probabilities={0: probabilities},
        _decompose_multiclass_prediction_rows=CentralWidget._decompose_multiclass_prediction_rows,
    )

    prediction_rows, probability_rows = CentralWidget._get_multiclass_prediction_rows(dummy)

    assert len(prediction_rows) == 1
    assert len(probability_rows) == 1
    assert len(prediction_rows[0]) == 3
    assert len(probability_rows[0]) == 3
    for row in prediction_rows[0]:
        np.testing.assert_array_equal(row, np.zeros(4, dtype=np.int16))
    for row in probability_rows[0]:
        np.testing.assert_array_equal(row, np.zeros(4, dtype=np.float32))


def _renamed_behavior_widget(saved_class_names: list[str]) -> SimpleNamespace:
    """A widget whose predictions were saved with the given classes, one frame per class."""
    n_classes = len(saved_class_names)
    return SimpleNamespace(
        _pose_est=SimpleNamespace(num_identities=1),
        _player_widget=SimpleNamespace(num_frames=n_classes + 1),
        _controls=SimpleNamespace(behaviors=["Amble", "Groom", "Rear"]),
        _multiclass_class_names=saved_class_names,
        _predictions={0: np.array([-1, *range(n_classes)], dtype=np.int8)},
        _probabilities={0: np.vstack([np.zeros(n_classes), np.eye(n_classes)])},
        _decompose_multiclass_prediction_rows=CentralWidget._decompose_multiclass_prediction_rows,
    )


def test_multiclass_predictions_follow_behaviors_that_changed_order() -> None:
    """Predictions are drawn for the behavior they were made for after a rename.

    "Walk" was renamed to "Amble", which the project lists first but the classifier last.
    """
    widget = _renamed_behavior_widget(["None", "Groom", "Rear", "Amble"])

    rows, probabilities = CentralWidget._get_multiclass_prediction_rows(widget)
    overlay = CentralWidget._build_multiclass_overlay_labels(widget)

    # the frames predicted as Amble, Groom and Rear are the last, second and third
    frames = {"None": 1, "Amble": 4, "Groom": 2, "Rear": 3}
    for row, probability, frame in zip(rows[0], probabilities[0], frames.values(), strict=True):
        assert np.flatnonzero(row == 2).tolist() == [frame]
        assert np.flatnonzero(probability).tolist() == [frame]
    np.testing.assert_array_equal(overlay[0], [0, 1, 3, 4, 2])


def test_multiclass_predictions_for_other_behaviors_are_not_drawn() -> None:
    """As many classes as the project has is not enough: they have to be the same ones."""
    widget = _renamed_behavior_widget(["None", "Groom", "Rear", "Jump"])

    rows, _ = CentralWidget._get_multiclass_prediction_rows(widget)

    assert len(rows[0]) == 4
    assert not np.any(rows[0])
    assert not np.any(CentralWidget._build_multiclass_overlay_labels(widget))


def test_classifier_is_kept_when_only_the_order_of_behaviors_changed() -> None:
    """A rename keeps the classifier's class order, so it still fits the project."""
    classifier = MultiClassClassifier(["Groom", "Amble"])
    widget = SimpleNamespace(
        _project=SimpleNamespace(
            settings_manager=SimpleNamespace(classifier_mode=ClassifierMode.MULTICLASS)
        ),
        _controls=SimpleNamespace(
            behaviors=["Amble", "Groom"], classifier_type=classifier.classifier_type
        ),
        _classifier=classifier,
    )
    CentralWidget._ensure_classifier_for_mode(widget)
    assert widget._classifier is classifier


def test_multiclass_overlay_ignores_class_indices_outside_the_saved_classes() -> None:
    """Bad saved predictions draw nothing rather than raising or wrapping around."""
    widget = _renamed_behavior_widget(["None", "Groom", "Rear", "Amble"])
    widget._predictions = {0: np.array([-1, 0, 4, 7, -3], dtype=np.int8)}

    overlay = CentralWidget._build_multiclass_overlay_labels(widget)

    np.testing.assert_array_equal(overlay[0], [0, 1, 0, 0, 0])
