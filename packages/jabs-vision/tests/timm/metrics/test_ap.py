"""Tests for AP and AR computation."""

from __future__ import annotations

import numpy as np
import pytest

from jabs.vision.timm.metrics.matching import MatchResult
from jabs.vision.timm.metrics.ranking import compute_ap_ar


def _make_match_result(
    tp_flags: list[bool],
    scores: list[float],
    num_gt: int,
    ignore_flags: list[bool] | None = None,
) -> MatchResult:
    """Create a MatchResult from simple lists.

    ``ignore_flags`` defaults to None, which leaves the field at its own empty
    default - the way a caller that does not deal in crowd ground truths builds
    one.
    """
    n = len(tp_flags)
    optional = (
        {} if ignore_flags is None else {"ignore_flags": np.array(ignore_flags, dtype=np.bool_)}
    )
    return MatchResult(
        tp_flags=np.array(tp_flags, dtype=np.bool_),
        scores=np.array(scores, dtype=np.float64),
        num_gt=num_gt,
        det_indices=np.arange(n, dtype=np.intp),
        gt_assignments=np.full(n, -1, dtype=np.intp),
        **optional,
    )


class TestComputeAPAR:
    """Tests for compute_ap_ar."""

    def test_perfect_detection(self) -> None:
        """All TPs with one GT gives AP=1.0 and AR=1.0."""
        mr = _make_match_result(tp_flags=[True], scores=[0.9], num_gt=1)
        ap, ar = compute_ap_ar([mr])
        assert ap == pytest.approx(1.0)
        assert ar == pytest.approx(1.0)

    def test_all_false_positives(self) -> None:
        """All FPs gives AP=0.0."""
        mr = _make_match_result(tp_flags=[False, False], scores=[0.9, 0.8], num_gt=1)
        ap, ar = compute_ap_ar([mr])
        assert ap == pytest.approx(0.0)
        assert ar == pytest.approx(0.0)

    def test_no_ground_truths(self) -> None:
        """No GTs returns AP=0, AR=0."""
        mr = _make_match_result(tp_flags=[False], scores=[0.9], num_gt=0)
        ap, ar = compute_ap_ar([mr])
        assert ap == pytest.approx(0.0)
        assert ar == pytest.approx(0.0)

    def test_no_detections(self) -> None:
        """No detections with GTs returns AP=0, AR=0."""
        mr = _make_match_result(tp_flags=[], scores=[], num_gt=5)
        ap, ar = compute_ap_ar([mr])
        assert ap == pytest.approx(0.0)
        assert ar == pytest.approx(0.0)

    def test_partial_recall(self) -> None:
        """One TP, one missed GT: AR=0.5."""
        mr = _make_match_result(tp_flags=[True], scores=[0.9], num_gt=2)
        ap, ar = compute_ap_ar([mr])
        assert ar == pytest.approx(0.5)
        # AP should be > 0 since we have a TP
        assert ap > 0.0

    def test_multi_image_aggregation(self) -> None:
        """Results from multiple images are aggregated correctly."""
        mr1 = _make_match_result(tp_flags=[True], scores=[0.9], num_gt=1)
        mr2 = _make_match_result(tp_flags=[True], scores=[0.8], num_gt=1)
        ap, ar = compute_ap_ar([mr1, mr2])
        assert ap == pytest.approx(1.0)
        assert ar == pytest.approx(1.0)

    def test_mixed_tp_fp_ordering(self) -> None:
        """Higher-scored TP followed by FP produces reasonable AP."""
        # TP at high score, FP at low score, 1 GT
        mr = _make_match_result(tp_flags=[True, False], scores=[0.9, 0.3], num_gt=1)
        ap, ar = compute_ap_ar([mr])
        assert ar == pytest.approx(1.0)
        # Perfect recall, but precision degrades. AP should still be 1.0
        # because the TP comes first and COCO interpolation takes max precision
        # at each recall level.
        assert ap == pytest.approx(1.0)

    def test_fp_before_tp(self) -> None:
        """FP at high score followed by TP reduces AP below 1.0."""
        mr = _make_match_result(tp_flags=[False, True], scores=[0.9, 0.8], num_gt=1)
        ap, ar = compute_ap_ar([mr])
        assert ar == pytest.approx(1.0)
        # Precision at recall=1.0 is 1/2, interpolated AP should be less than 1.0
        assert ap < 1.0

    def test_multiple_images_partial(self) -> None:
        """Multiple images with partial detections."""
        # Image 1: TP
        mr1 = _make_match_result(tp_flags=[True], scores=[0.9], num_gt=1)
        # Image 2: FP
        mr2 = _make_match_result(tp_flags=[False], scores=[0.5], num_gt=1)

        ap, ar = compute_ap_ar([mr1, mr2])
        assert ar == pytest.approx(0.5)  # 1 TP / 2 GT total
        assert 0.0 < ap < 1.0

    def test_empty_match_results_list(self) -> None:
        """Empty list of match results returns zeros."""
        ap, ar = compute_ap_ar([])
        assert ap == pytest.approx(0.0)
        assert ar == pytest.approx(0.0)


def test_ignored_detection_is_not_a_false_positive() -> None:
    """A crowd-matched detection is dropped instead of counting against precision."""
    mr = _make_match_result(
        tp_flags=[True, False],
        scores=[0.9, 0.8],
        num_gt=1,
        ignore_flags=[False, True],
    )
    ap, ar = compute_ap_ar([mr])
    assert ar == pytest.approx(1.0)
    assert ap == pytest.approx(1.0)


def test_ignored_detections_dropped_when_another_image_omits_flags() -> None:
    """Ignore flags still apply when another image leaves ``ignore_flags`` empty.

    ``ignore_flags`` is optional on MatchResult, so an image with no crowd
    ground truths may leave it empty. That must not stop the crowd-matched
    detections of the other images from being dropped.
    """
    # one TP plus one crowd-matched detection that must be dropped
    with_crowd = _make_match_result(
        tp_flags=[True, False],
        scores=[0.9, 0.8],
        num_gt=1,
        ignore_flags=[False, True],
    )
    # a second image, built without ignore flags at all
    without_crowd = _make_match_result(tp_flags=[True], scores=[0.7], num_gt=1)

    ap, ar = compute_ap_ar([with_crowd, without_crowd])
    assert ar == pytest.approx(1.0)
    assert ap == pytest.approx(1.0)


def test_every_detection_ignored_returns_zeros() -> None:
    """Dropping every detection leaves nothing to build a PR curve from."""
    mr = _make_match_result(
        tp_flags=[False],
        scores=[0.9],
        num_gt=1,
        ignore_flags=[True],
    )
    ap, ar = compute_ap_ar([mr])
    assert ap == pytest.approx(0.0)
    assert ar == pytest.approx(0.0)


def test_integer_ignore_flags_are_read_as_a_mask() -> None:
    """Ignore flags given as 0/1 integers drop the same detections as booleans.

    Includes an image without flags, whose boolean padding would otherwise be
    promoted to integers alongside them.
    """
    with_int_flags = MatchResult(
        tp_flags=np.array([True, False], dtype=np.bool_),
        scores=np.array([0.9, 0.8], dtype=np.float64),
        num_gt=1,
        det_indices=np.arange(2, dtype=np.intp),
        gt_assignments=np.full(2, -1, dtype=np.intp),
        ignore_flags=np.array([0, 1], dtype=np.int64),
    )
    without_flags = _make_match_result(tp_flags=[True], scores=[0.7], num_gt=1)

    ap, ar = compute_ap_ar([with_int_flags, without_flags])

    assert ap == pytest.approx(1.0)
    assert ar == pytest.approx(1.0)
