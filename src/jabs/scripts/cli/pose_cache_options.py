"""The shared ``--cache-dir`` Click option for commands that open a pose file.

``convert-to-nwb``, ``compute-features``, ``draw-path`` and ``export-video`` all
hand their ``--cache-dir`` value to :func:`~jabs.io.pose_estimation.open_pose_file`,
which uses it to keep the converted form of a legacy ``*_pose_est_v<N>.h5`` file
so a later run can reuse it. The flag therefore has to mean the same thing in
every one of those commands, but it was declared separately in each, so its
spelling, type, default and help text were written out four times with nothing
keeping the copies in agreement.

Declaring it once here removes that risk, in the same way
:mod:`.label_remap_options` does for the identity-matching flags: each command
applies :data:`pose_cache_dir_option` instead of repeating the declaration.
"""

from __future__ import annotations

from pathlib import Path

import click

__all__ = ["pose_cache_dir_option"]

#: Click decorator adding ``--cache-dir`` to a command.
#:
#: ``click.option`` builds a fresh ``Option`` each time the decorator it returns
#: is applied, so one module-level decorator can be shared by every command
#: without them sharing parameter state.
pose_cache_dir_option = click.option(
    "--cache-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=(
        "Directory to keep conversions of legacy *_pose_est_v<N>.h5 pose files in, so "
        "later runs reuse them. By default a legacy file is converted into a temporary "
        "directory removed when the command finishes."
    ),
)
