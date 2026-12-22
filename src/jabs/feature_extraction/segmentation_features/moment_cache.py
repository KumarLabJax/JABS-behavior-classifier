from math import comb

import cv2
import numpy as np
import numpy.typing as npt

from jabs.core.pose_protocol import PoseLike
from jabs.core.types import SegmentationWindow

# raw (spatial) moment keys returned by cv2.moments; these depend on the image origin,
# unlike the central (mu) and normalized (nu) moments
_RAW_MOMENT_KEYS = ("m00", "m10", "m01", "m20", "m11", "m02", "m30", "m21", "m12", "m03")


def _shift_raw_moments(moments: dict[str, float], x0: float, y0: float) -> dict[str, float]:
    """Translate raw image moments computed with the origin at (x0, y0) back to (0, 0).

    For pixel coordinates x = x' + x0 and y = y' + y0, the binomial expansion gives
    m_pq = sum_i sum_j C(p, i) C(q, j) x0^(p-i) y0^(q-j) m'_ij. Central and normalized
    moments are translation invariant and are returned unchanged.

    Args:
        moments: Moments from cv2.moments for an image whose (0, 0) pixel is at (x0, y0).
        x0: X offset of the image origin.
        y0: Y offset of the image origin.

    Returns:
        Copy of ``moments`` with the raw moments relative to (0, 0).
    """
    shifted = dict(moments)
    for key in _RAW_MOMENT_KEYS:
        p, q = int(key[1]), int(key[2])
        shifted[key] = sum(
            comb(p, i) * comb(q, j) * x0 ** (p - i) * y0 ** (q - j) * moments[f"m{i}{j}"]
            for i in range(p + 1)
            for j in range(q + 1)
        )
    return shifted


def _shift_raw_moment_columns(
    moments: npt.NDArray[np.float64],
    keys: list[str],
    origins: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Translate the raw moments of many frames back to (0, 0) at once.

    The array form of :func:`_shift_raw_moments`: row ``f`` of ``moments`` holds
    one frame's moments (columns named by ``keys``) for an image whose (0, 0) pixel
    is at ``origins[f]``. It evaluates the same expansion with the same terms in the
    same order, so for integer origins (pixel offsets) the results are identical.

    Args:
        moments: Moments, shape ``(n_frames, len(keys))``.
        keys: cv2.moments key of each column.
        origins: ``(x0, y0)`` of each frame's image origin, shape ``(n_frames, 2)``.

    Returns:
        Copy of ``moments`` with the raw moment columns relative to (0, 0).
    """
    x0, y0 = origins[:, 0], origins[:, 1]
    column = {key: i for i, key in enumerate(keys)}
    shifted = moments.copy()
    for key in _RAW_MOMENT_KEYS:
        p, q = int(key[1]), int(key[2])
        total = np.zeros(len(moments))
        for i in range(p + 1):
            for j in range(q + 1):
                total += (
                    comb(p, i)
                    * comb(q, j)
                    * x0 ** (p - i)
                    * y0 ** (q - j)
                    * moments[:, column[f"m{i}{j}"]]
                )
        shifted[:, column[key]] = total
    return shifted


class MomentInfo:
    """Cached per-frame OpenCV image moments and contours for a single identity.

    Computed once per identity and shared across segmentation feature modules. Raw
    (``m*``) and central (``mu*``) moments are scaled by ``pixel_scale**(p + q + 2)`` to
    convert pixel units to cm, while normalized central moments (``nu*``) are
    dimensionless (``get_pixel_power`` returns ``0``) and are left unscaled.

    ``get_moment(frame, key)`` and ``get_moment_array(key)`` retrieve cached moment
    values. Segmentation is read one window at a time (``iter_segmentation``); only the
    valid contours of each frame are kept.

    Args:
        poses: Pose data with segmentation for one video.
        identity: Identity to compute moments for.
        pixel_scale: Scale factor to convert pixel distances to cm.
    """

    def __init__(self, poses: PoseLike, identity: int, pixel_scale: float):
        # These keys are necessary because opencv returns a dict which may not always be sorted
        self._moment_keys = list(cv2.moments(np.empty(0)))
        self._moment_conversion_powers = [
            self.get_pixel_power(feature_name) for feature_name in self._moment_keys
        ]
        moment_scale = self._moment_scale_factors(pixel_scale, self._moment_conversion_powers)
        self._poses = poses
        self._pixel_scale = pixel_scale
        self._moments = np.zeros(
            (self._poses.num_frames, len(self._moment_keys)), dtype=np.float32
        )
        self._seg_data: list[list[npt.NDArray[np.int32]]] = []
        self._seg_flags: list[npt.NDArray[np.bool_]] = []
        for window in self._poses.iter_segmentation(identity):
            for i in range(len(window.contour_count)):
                contours, flags = self.frame_contours(window, i)
                self._seg_data.append(contours)
                self._seg_flags.append(flags)

        # Moments are computed for each frame's bounding-box image, then translated
        # back to frame coordinates for all frames at once: per frame, the
        # translation in Python cost more than rendering and measuring the contours.
        local = np.full((self._poses.num_frames, len(self._moment_keys)), np.nan)
        origins = np.zeros((self._poses.num_frames, 2))
        for frame, contours in enumerate(self._seg_data):
            # No segmentation data was present, skip calculating moments
            if len(contours) < 1:
                continue
            moments, origins[frame] = self._local_moments(contours)
            local[frame] = [moments[key] for key in self._moment_keys]
        shifted = _shift_raw_moment_columns(local, self._moment_keys, origins)
        self._moments[:] = shifted.astype(moment_scale.dtype) * moment_scale

    @staticmethod
    def _moment_scale_factors(pixel_scale: float, powers: list[int]) -> npt.NDArray[np.floating]:
        """Per-moment factors converting moments from pixel to cm units.

        Moments used to be scaled one value at a time, as a Python float times
        ``np.power(pixel_scale, power)``, so the precision followed the type of
        ``pixel_scale``: float32 arithmetic for ``np.float32`` (as read from pose files),
        float64 for a Python float, ``np.float64``, or an integer. The returned dtype
        reproduces that, so multiplying the moments (cast to the same dtype) by these
        factors gives the original values.

        Args:
            pixel_scale: Scale factor to convert pixel distances to cm.
            powers: Pixel power of each moment.

        Returns:
            ``pixel_scale ** power`` for each moment, in the dtype of the original
            ``python_float * np.power(pixel_scale, power)``.
        """
        factors = [np.power(pixel_scale, power) for power in powers]
        dtype = np.result_type(1.0 * factors[0])
        return np.array(factors, dtype=dtype)

    def get_pixel_power(self, key: str) -> int:
        """Return the pixel-scale exponent for converting an OpenCV moment key to cm units.

        Raw (``m*``) and central (``mu*``) moments scale as ``length**(p + q + 2)``.
        Normalized central moments (``nu_{p,q} = mu_{p,q} / m00**(1 + (p + q) / 2)``) are
        dimensionless, so their pixel-scale exponent is ``0``; leaving them unscaled keeps
        both ``nu*`` and ``HuMoments`` invariant to ``cm_per_pixel`` across rigs.

        Args:
            key: OpenCV image moment key (e.g., ``"m00"``, ``"mu20"``, ``"nu20"``).

        Returns:
            Integer exponent applied to ``pixel_scale`` for converting ``key`` from
            pixel space to cm space.
        """
        if key.startswith("nu"):
            return 0
        # Only works for image moments 0-9 on either dimension
        # opencv only does the first 3 moments (0-2)
        return int(key[-1]) + int(key[-2]) + 2

    def get_moment(self, frame, key):
        """retrieve a single moment value

        Args:
            frame: frame to retrieve moment data
            key: key of moment data to retrieve

        Returns:
            moment value
        """
        key_idx = self._moment_keys.index(key)
        return self._moments[frame, key_idx]

    def get_moment_array(self, key: str) -> npt.NDArray[np.float32]:
        """retrieve one moment for every frame

        Args:
            key: key of moment data to retrieve

        Returns:
            moment values with shape (n_frames,); NaN where there is no segmentation
        """
        return self._moments[:, self._moment_keys.index(key)]

    def get_all_moments(self, frame):
        """retrieve moments for a frame

        Args:
            frame: frame to retrieve moment data

        Returns:
            dict of moment data
        """
        return dict(zip(self._moment_keys, self._moments[frame], strict=False))

    def get_trimmed_contours(self, frame):
        """retrieves a contour for a specific frame

        Args:
            frame: frame to retrieve contour data

        Returns:
            an opencv-complaint list of contours
        """
        return self._seg_data[frame]

    def get_flags(self, frame: int) -> npt.NDArray[np.bool_]:
        """retrieves the internal/external flags for a specific frame

        Args:
            frame: frame to retrieve flags

        Returns:
            bool vector aligned with :meth:`get_trimmed_contours`: True where the
            contour is external, False where it is internal (a hole)
        """
        return self._seg_flags[frame]

    @staticmethod
    def frame_contours(
        window: SegmentationWindow, index: int
    ) -> tuple[list[npt.NDArray[np.int32]], npt.NDArray[np.bool_]]:
        """Extract one frame's valid contours and their external flags from a window.

        Without external flags in the source every contour is taken as external.

        Args:
            window: Segmentation window holding the frame.
            index: Frame index within the window.

        Returns:
            The opencv-compliant contour list (each contour ``(L, 2)`` int32 with
            ``L >= 1``) and the matching bool external flags.
        """
        count = int(window.contour_count[index])
        lengths = window.contour_length[index, :count]
        valid = lengths > 0
        contours = [
            window.contours[index, c, : int(lengths[c])].astype(np.int32, copy=False)
            for c in np.flatnonzero(valid)
        ]
        if window.external_flag is None:
            flags = np.ones(len(contours), dtype=bool)
        else:
            flags = np.asarray(window.external_flag[index, :count], dtype=bool)[valid]
        return contours, flags

    @staticmethod
    def calculate_moments(contour_list: list[npt.NDArray[np.int32]]) -> dict[str, float]:
        """Renders the contour data onto an image to calculate the moments

        The contours are filled into an image covering only their bounding box, rather
        than the whole frame, and the raw moments are then translated back to frame
        coordinates. This gives the same pixels as rendering onto a full frame while
        scanning far fewer of them.

        Args:
            contour_list: list of polygons, the format opencv returns
                from cv2.findContours

        Returns:
            dict of cv2.moments image moments, in frame pixel coordinates
        """
        moments, (x0, y0) = MomentInfo._local_moments(contour_list)
        return _shift_raw_moments(moments, x0, y0)

    @staticmethod
    def _local_moments(
        contour_list: list[npt.NDArray[np.int32]],
    ) -> tuple[dict[str, float], tuple[float, float]]:
        """Render contours into their bounding-box image and return its moments.

        Args:
            contour_list: Non-empty list of ``(L, 2)`` int32 contours.

        Returns:
            cv2.moments of the image, whose (0, 0) pixel is the bounding box's
            top-left corner, and that corner's ``(x0, y0)`` frame coordinates.
        """
        points = contour_list[0] if len(contour_list) == 1 else np.concatenate(contour_list)
        x0, y0, width, height = cv2.boundingRect(points.reshape(-1, 2))
        # Render the contours, translated so the bounding box starts at (0, 0)
        render = np.zeros((height, width, 1), dtype=np.uint8)
        _ = cv2.drawContours(render, contour_list, -1, [1], -1, offset=(-x0, -y0))
        return cv2.moments(render), (float(x0), float(y0))
