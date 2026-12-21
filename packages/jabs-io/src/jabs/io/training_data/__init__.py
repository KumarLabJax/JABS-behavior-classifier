"""Reading and writing JABS training data files.

A training data file holds the labeled features exported from a JABS project,
so a classifier can be trained outside the project. The HDF5 layout is
documented in :mod:`jabs.io.training_data.hdf5`.
"""

from .hdf5 import (
    TrainingFileFormatError,
    read_multiclass_training_data,
    read_project_settings,
    read_training_data,
    write_multiclass_training_data,
    write_project_settings,
    write_training_data,
)

__all__ = [
    "TrainingFileFormatError",
    "read_multiclass_training_data",
    "read_project_settings",
    "read_training_data",
    "write_multiclass_training_data",
    "write_project_settings",
    "write_training_data",
]
