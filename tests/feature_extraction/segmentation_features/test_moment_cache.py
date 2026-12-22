"""Tests for MomentInfo image moment computation."""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt
import pytest

from jabs.feature_extraction.segmentation_features.moment_cache import (
    MomentInfo,
    _shift_raw_moment_columns,
    _shift_raw_moments,
)


def _full_frame_moments(contour_list: list[npt.NDArray[np.int32]]) -> dict[str, float]:
    """Reference implementation: render the contours onto a full frame from (0, 0)."""
    frame_size = int(np.max(np.concatenate(contour_list))) + 1
    render = np.zeros((frame_size, frame_size, 1), dtype=np.uint8)
    cv2.drawContours(render, contour_list, -1, [1], -1)
    return cv2.moments(render)


def _assert_moments_match(actual: dict[str, float], expected: dict[str, float]) -> None:
    """Assert two cv2.moments dicts agree to within float64 rounding."""
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        assert actual[key] == pytest.approx(value, rel=1e-6, abs=1e-9), key


def _rect(x: int, y: int, w: int, h: int) -> npt.NDArray[np.int32]:
    """Rectangle contour with top-left corner (x, y)."""
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.int32)


@pytest.mark.parametrize(
    "contours",
    [
        [_rect(0, 0, 10, 5)],
        [_rect(300, 120, 40, 18)],
        [_rect(500, 20, 12, 30), _rect(560, 70, 8, 8)],
        # nested contour, filled in as with the full-frame rendering
        [_rect(200, 200, 50, 50), _rect(210, 210, 10, 10)],
        [np.array([[400, 300], [460, 310], [430, 380]], dtype=np.int32)],
        [np.array([[250, 250]], dtype=np.int32)],
    ],
    ids=["origin", "offset", "two_blobs", "nested", "triangle", "single_point"],
)
def test_calculate_moments_matches_full_frame(contours: list[npt.NDArray[np.int32]]) -> None:
    """Bounding-box rendering gives the same moments as rendering the whole frame."""
    _assert_moments_match(MomentInfo.calculate_moments(contours), _full_frame_moments(contours))


def test_shift_raw_moments_zero_offset_is_identity() -> None:
    """Shifting by (0, 0) leaves the moments unchanged."""
    moments = cv2.moments(np.ones((4, 6), dtype=np.uint8))
    assert _shift_raw_moments(moments, 0.0, 0.0) == moments


def test_shift_raw_moments_leaves_central_moments_unchanged() -> None:
    """Central and normalized moments are translation invariant and are not modified."""
    moments = cv2.moments(np.ones((4, 6), dtype=np.uint8))
    shifted = _shift_raw_moments(moments, 7.0, 3.0)
    for key in moments:
        if key.startswith(("mu", "nu")):
            assert shifted[key] == moments[key]
    assert shifted["m00"] == moments["m00"]
    assert shifted["m10"] == pytest.approx(moments["m10"] + 7.0 * moments["m00"])


@pytest.mark.parametrize("pixel_scale", [1.0, 0.05])
def test_moment_info_matches_full_frame_reference(seg_data: dict, pixel_scale: float) -> None:
    """MomentInfo stores full-frame moments scaled to cm, and NaN where there is no mask."""
    info = MomentInfo(seg_data["pose_est_v6"], 1, pixel_scale)
    keys = list(cv2.moments(np.empty(0)))
    scale = np.array([pixel_scale ** info.get_pixel_power(k) for k in keys])

    frames_with_contours = 0
    for frame in range(info._moments.shape[0]):
        contours = info.get_trimmed_contours(frame)
        if len(contours) == 0:
            assert np.all(np.isnan(info._moments[frame]))
            continue
        frames_with_contours += 1
        reference = _full_frame_moments(contours)
        expected = np.array([reference[k] for k in keys]) * scale
        np.testing.assert_allclose(info._moments[frame], expected, rtol=1e-5, atol=1e-12)
    assert frames_with_contours > 0


@pytest.mark.parametrize(
    "pixel_scale",
    [0.07928075, np.float32(0.07928075), np.float64(0.07928075), 1, np.int64(1)],
    ids=["python_float", "numpy_float32", "numpy_float64", "python_int", "numpy_int"],
)
def test_moment_scaling_matches_original_scalar_arithmetic(
    seg_data: dict, pixel_scale: float
) -> None:
    """Stored moments equal the original per-value ``moment * np.power(scale, power)``.

    Pose files store ``cm_per_pixel`` as ``np.float32``, which made that product a
    float32 computation, while Python float and integer scales use float64.
    """
    info = MomentInfo(seg_data["pose_est_v6"], 1, pixel_scale)
    keys = list(cv2.moments(np.empty(0)))
    powers = [info.get_pixel_power(k) for k in keys]

    checked = 0
    for frame in range(info._moments.shape[0]):
        contours = info.get_trimmed_contours(frame)
        if len(contours) == 0:
            continue
        moments = MomentInfo.calculate_moments(contours)
        expected = np.array(
            [moments[k] * np.power(pixel_scale, p) for k, p in zip(keys, powers, strict=True)],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(info._moments[frame], expected)
        checked += 1
    assert checked > 0


def test_get_pixel_power_zero_for_normalized_moments(seg_data: dict) -> None:
    """Normalized central moments (nu*) are dimensionless and have pixel power 0."""
    info = MomentInfo(seg_data["pose_est_v6"], 1, 1.0)
    for key in cv2.moments(np.empty(0)):
        if key.startswith("nu"):
            assert info.get_pixel_power(key) == 0, key
        else:
            expected_power = int(key[-1]) + int(key[-2]) + 2
            assert info.get_pixel_power(key) == expected_power, key


def test_normalized_moments_are_invariant_to_pixel_scale(seg_data: dict) -> None:
    """MomentInfo keeps dimensionless nu* identical across pixel scales while scaling m*/mu*."""
    pose = seg_data["pose_est_v6"]
    info_unit = MomentInfo(pose, 1, 1.0)
    for scale in (0.05, 0.02):
        info_scaled = MomentInfo(pose, 1, scale)
        for key in ("nu20", "nu11", "nu02", "nu30", "nu21", "nu12", "nu03"):
            np.testing.assert_allclose(
                info_scaled.get_moment_array(key),
                info_unit.get_moment_array(key),
                rtol=1e-6,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"{key} changed with pixel_scale={scale}",
            )
        np.testing.assert_allclose(
            info_scaled.get_moment_array("m00"),
            info_unit.get_moment_array("m00") * (scale**2),
            rtol=1e-5,
            atol=1e-9,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            info_scaled.get_moment_array("mu20"),
            info_unit.get_moment_array("mu20") * (scale**4),
            rtol=1e-5,
            atol=1e-9,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            info_scaled.get_moment_array("mu30"),
            info_unit.get_moment_array("mu30") * (scale**5),
            rtol=1e-5,
            atol=1e-9,
            equal_nan=True,
        )


def test_shift_raw_moment_columns_matches_per_frame_shift() -> None:
    """Shifting all frames at once gives exactly the per-frame result for pixel offsets."""
    rng = np.random.default_rng(0)
    keys = list(cv2.moments(np.empty(0)))
    frames = [cv2.moments((rng.random((20, 30)) > 0.5).astype(np.uint8)) for _ in range(50)]
    origins = rng.integers(0, 2000, size=(50, 2)).astype(np.float64)
    moments = np.array([[m[k] for k in keys] for m in frames])

    shifted = _shift_raw_moment_columns(moments, keys, origins)

    for row, (m, (x0, y0)) in enumerate(zip(frames, origins, strict=True)):
        expected = _shift_raw_moments(m, float(x0), float(y0))
        np.testing.assert_array_equal(shifted[row], [expected[k] for k in keys])


def _previous_moments(contour_list: list[npt.NDArray[np.int32]]) -> dict[str, float]:
    """MomentInfo's per-frame moment calculation before moments were shifted in batch."""
    points = np.concatenate(contour_list).reshape(-1, 2)
    x0, y0 = points.min(axis=0)
    width, height = points.max(axis=0) - (x0, y0) + 1
    render = np.zeros((int(height), int(width), 1), dtype=np.uint8)
    cv2.drawContours(render, contour_list, -1, [1], -1, offset=(-int(x0), -int(y0)))
    return _shift_raw_moments(cv2.moments(render), float(x0), float(y0))


@pytest.mark.parametrize("pixel_scale", [1.0, np.float32(0.07928075)], ids=["pixel", "cm"])
def test_moment_info_matches_previous_implementation_exactly(
    seg_data: dict, pixel_scale: float
) -> None:
    """Batching the moment shift changes no stored value, so features need no new version."""
    info = MomentInfo(seg_data["pose_est_v6"], 1, pixel_scale)
    keys = list(cv2.moments(np.empty(0)))
    scale = MomentInfo._moment_scale_factors(pixel_scale, [info.get_pixel_power(k) for k in keys])

    checked = 0
    for frame in range(info._moments.shape[0]):
        contours = info.get_trimmed_contours(frame)
        if len(contours) == 0:
            assert np.all(np.isnan(info._moments[frame]))
            continue
        moments = _previous_moments(contours)
        expected = np.array([moments[k] for k in keys], dtype=scale.dtype) * scale
        np.testing.assert_array_equal(info._moments[frame], expected.astype(np.float32))
        checked += 1
    assert checked > 0
