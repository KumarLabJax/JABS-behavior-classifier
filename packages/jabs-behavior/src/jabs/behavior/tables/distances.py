"""Distance an identity traveled in each frame, the input to the tables' distance columns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

# Speed above which a frame counts toward ``distance_threshold``, in the speed's
# own distance unit per second (cm/s when the features were computed in cm). The
# same threshold JABS-postprocess used.
DISTANCE_THRESHOLD_SPEED: float = 5.0


@dataclass(frozen=True)
class FrameDistances:
    """Distance one identity traveled in each frame of a video.

    Each array has one value per frame. A frame whose speed is unknown (NaN)
    contributes no distance, so sums over a run of frames skip it.

    Attributes:
        distance: Distance from the centroid speed.
        distance_threshold: Like ``distance``, but zero in frames whose
            centroid speed is not above the threshold.
        distance_seg: Distance from the segmentation centroid speed, or None
            when the pose has no segmentation.
    """

    distance: npt.NDArray[np.float64]
    distance_threshold: npt.NDArray[np.float64]
    distance_seg: npt.NDArray[np.float64] | None

    @classmethod
    def from_speeds(
        cls,
        centroid_speed: npt.NDArray[np.floating],
        fps: float,
        segmentation_speed: npt.NDArray[np.floating] | None = None,
        threshold: float = DISTANCE_THRESHOLD_SPEED,
    ) -> FrameDistances:
        """Build per-frame distances from per-frame speeds.

        Args:
            centroid_speed: Centroid speed in each frame, in distance per second.
            fps: Frame rate of the video, in frames per second.
            segmentation_speed: Segmentation centroid speed in each frame, or
                None when the pose has no segmentation.
            threshold: Speed a frame must exceed to count toward
                ``distance_threshold``.

        Returns:
            The distance traveled in each frame.

        Raises:
            ValueError: If ``fps`` is not positive, or the speeds differ in length.
        """
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        speed = np.asarray(centroid_speed, dtype=np.float64)
        distance = np.nan_to_num(speed / fps, nan=0.0)
        # NaN > threshold is False, so a frame of unknown speed adds nothing here either
        distance_threshold = np.where(speed > threshold, distance, 0.0)

        distance_seg = None
        if segmentation_speed is not None:
            seg = np.asarray(segmentation_speed, dtype=np.float64)
            if seg.shape != speed.shape:
                raise ValueError(
                    f"segmentation_speed has shape {seg.shape}, centroid_speed {speed.shape}"
                )
            distance_seg = np.nan_to_num(seg / fps, nan=0.0)

        return cls(distance, distance_threshold, distance_seg)

    @property
    def num_frames(self) -> int:
        """Number of frames the distances cover."""
        return len(self.distance)


def interval_sums(
    values: npt.NDArray[np.float64],
    starts: npt.NDArray[np.integer],
    ends: npt.NDArray[np.integer],
) -> npt.NDArray[np.float64]:
    """Sum ``values`` over each half-open frame interval ``[start, end)``.

    Args:
        values: One value per frame.
        starts: First frame of each interval.
        ends: Frame after the last frame of each interval.

    Returns:
        The sum over each interval.
    """
    cumulative = np.concatenate(([0.0], np.cumsum(values)))
    return cumulative[ends] - cumulative[starts]
