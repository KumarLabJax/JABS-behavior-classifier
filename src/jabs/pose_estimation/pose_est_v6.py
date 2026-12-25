import logging
import threading
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt

from .pose_est_v5 import PoseEstimationV5

logger = logging.getLogger(__name__)


class PoseEstimationV6(PoseEstimationV5):
    """Pose estimation handler for version 6 pose files with segmentation support.

    Extends PoseEstimationV5 to add reading and management of image segmentation data
    (instance and long-term segmentation IDs, segmentation flags, and segmentation masks)
    from pose v6 HDF5 files. Provides methods to access segmentation data per identity
    and per frame, as well as utilities for sorting and retrieving segmentation arrays.

    Args:
        file_path (Path): Path to the pose HDF5 file.
        cache_dir (Path | None): Optional cache directory for intermediate data.
        fps (int): Frames per second for the video.

    Methods:
        get_seg_id(frame_index, identity): Get long-term segmentation ID for a frame and identity.
        get_segmentation_data(identity): Get segmentation mask array for an identity.
        get_segmentation_flags(identity): Get segmentation internal/external flags for an identity.
        get_segmentation_data_per_frame(frame_index, identity): Get segmentation mask for a specific frame and identity.
        format_major_version: Returns the major version of the pose file format (6).
    """

    def __init__(self, file_path: Path, cache_dir: Path | None = None, fps: int = 30):
        super().__init__(file_path, cache_dir, fps)

        # v6 properties: segmentation arrays can be gigabytes for long videos, so inspect
        # presence lazily in __init__ and defer reading/sorting until accessed.
        self._seg_lock = threading.Lock()
        self._seg_loaded = False
        self._seg_dict_store: dict[str, np.ndarray | None] = {
            "instance_seg_id": None,
            "longterm_seg_id": None,
            "seg_external_flag": None,
            "seg_data": None,
        }
        with h5py.File(self._path, "r") as pose_h5:
            self._has_segmentation = bool(
                "poseest" in pose_h5 and "seg_data" in pose_h5["poseest"]
            )

    def _ensure_segmentation_loaded(self) -> dict[str, np.ndarray | None]:
        """Lazily load and sort segmentation data from the source pose HDF5 file."""
        if self._seg_loaded:
            return self._seg_dict_store
        with self._seg_lock:
            if self._seg_loaded:
                return self._seg_dict_store
            logger.debug("Opening v6 pose file for segmentation data: %s", self._path)
            with h5py.File(self._path, "r") as pose_h5:
                available_keys = set(pose_h5["poseest"].keys()) & set(self._seg_dict_store.keys())
                logger.debug("Segmentation keys found in file: %s", sorted(available_keys))
                for seg_key in available_keys:
                    self._seg_dict_store[seg_key] = pose_h5[f"poseest/{seg_key}"][:]
                    logger.debug(
                        "Loaded %s: shape=%s dtype=%s",
                        seg_key,
                        self._seg_dict_store[seg_key].shape,
                        self._seg_dict_store[seg_key].dtype,
                    )

            if self._seg_dict_store["seg_data"] is not None:
                logger.debug("Sorting seg_data...")
                self._seg_dict_store["seg_data"] = self._segmentation_sort(
                    self._seg_dict_store["seg_data"],
                    self._seg_dict_store["longterm_seg_id"],
                )
            if self._seg_dict_store["seg_external_flag"] is not None:
                logger.debug("Sorting seg_external_flag...")
                self._seg_dict_store["seg_external_flag"] = self._segmentation_sort(
                    self._seg_dict_store["seg_external_flag"],
                    self._seg_dict_store["longterm_seg_id"],
                )
            self._has_segmentation = self._seg_dict_store["seg_data"] is not None
            self._seg_loaded = True
            return self._seg_dict_store

    @property
    def _segmentation_dict(self) -> dict[str, np.ndarray | None]:
        """Return loaded segmentation arrays, loading them lazily on first access."""
        return self._ensure_segmentation_loaded()

    def get_seg_id(self, frame_index: int, identity: int) -> np.ndarray[Any, Any] | None:
        """get segmentation for a given frame and identity."""
        if self._segmentation_dict["longterm_seg_id"] is None:
            return None
        else:
            return self._segmentation_dict["longterm_seg_id"][frame_index, identity]

    @classmethod
    def _segmentation_sort(cls, seg_data: np.ndarray, longterm_seg_id: np.ndarray) -> np.ndarray:
        """This method attempts to sort the segmentation data according to the longterm segmentation id.

        Args:
            seg_data: segmentation data with the first 2 dimensions
                being [frame,animal]
            longterm_seg_id: identities to sort by, beginning with 1 (0
                reserved for invalid data)

        Returns:
            sorted segmentation data
        """
        logger.debug(
            "_segmentation_sort: seg_data shape=%s, longterm_seg_id shape=%s",
            seg_data.shape,
            longterm_seg_id.shape,
        )
        # Copy the data into the new array, sorted
        # Note that the -1 is the default for missing data
        sorted_seg_data = np.zeros_like(seg_data) - 1
        # Need to do a loop here because numpy doesn't allow sorting 2D indices for differently shaped arrays
        for animal_idx in np.arange(seg_data.shape[1]):
            # Detect which frames have valid data
            detected_idxs = longterm_seg_id == animal_idx + 1
            animal_preset_frames = np.any(detected_idxs, axis=1)
            n_dest = int(animal_preset_frames.sum())
            n_src = int(detected_idxs.sum())
            logger.debug(
                "animal_idx=%d: detected_idxs sum=%d, animal_preset_frames sum=%d",
                animal_idx,
                n_src,
                n_dest,
            )
            if n_src != n_dest:
                # Find the frames where multiple detections exist for this animal
                multi_frames = np.where(detected_idxs.sum(axis=1) > 1)[0]
                logger.debug(
                    "animal_idx=%d: shape mismatch (src=%d, dest=%d); "
                    "frames with >1 detection: %s",
                    animal_idx,
                    n_src,
                    n_dest,
                    multi_frames,
                )
            # Sort the data
            sorted_seg_data[animal_preset_frames, animal_idx, ...] = seg_data[
                np.where(detected_idxs)
            ]
        return sorted_seg_data

    def get_segmentation_data(self, identity: int) -> np.ndarray | None:
        """Given a particular identity, return the appropriate segmentation data.

        Args:
            identity: identity to return segmentation data for.

        Returns:
            the ndarray of segmentation data (if it exists) otherwise
            the function returns None.
        """
        if self._segmentation_dict["seg_data"] is None:
            return None
        else:
            return self._segmentation_dict["seg_data"][:, identity, ...]

    def get_segmentation_data_by_identity(
        self,
    ) -> npt.NDArray[np.signedinteger[Any]] | None:
        """Return the segmentation data for every identity, identity axis first.

        Only the file's real identities are included: the stored array can have spare
        identity slots beyond ``len(self.identities)``, which are dropped here. The result
        is a view of the array this object already holds, not a copy:
        ``seg_data`` can be gigabytes for a long video, and stacking
        :meth:`get_segmentation_data` over the identities would duplicate it.

        Returns:
            Array of shape (num_identities, num_frames, num_contours, num_vertices, 2)
            sharing memory with the stored data, or None if the file has no segmentation.
        """
        seg_data = self._segmentation_dict["seg_data"]
        if seg_data is None:
            return None
        return np.moveaxis(seg_data[:, : len(self.identities), ...], 1, 0)

    def get_segmentation_flags(self, identity: int) -> np.ndarray | None:
        """Given a particular identity, return the appropriate segmentation internal/external flags.

        Args:
            identity: identity to return segmentation flags for.

        Returns:
            the ndarray of segmentation flags (if it exists) otherwise
            the function returns None.
        """
        if self._segmentation_dict["seg_external_flag"] is None:
            return None
        else:
            return self._segmentation_dict["seg_external_flag"][:, identity, ...]

    def get_segmentation_data_per_frame(self, frame_index, identity: int) -> np.ndarray | None:
        """Given a particular identity, return the appropriate segmentation data.

        Args:
            identity: identity to return segmentation data for.
            frame_index: index of the frame to return segmentation data
                for.

        Returns:
            the ndarray of segmentation data (if it exists) otherwise
            the function returns None.
        """
        if self._segmentation_dict["seg_data"] is None:
            return None
        else:
            return self._segmentation_dict["seg_data"][frame_index, identity, ...]

    @property
    def format_major_version(self) -> int:
        """Returns the major version of the pose file format."""
        return 6

    @property
    def has_segmentation(self) -> bool:
        """Returns True if segmentation data is available."""
        if self._seg_loaded:
            return self._seg_dict_store["seg_data"] is not None
        return self._has_segmentation
