"""Native PySide6 3-mode Bout-Visualizer (BV) comparison window and widgets."""

from __future__ import annotations

from .controls import ContinuumControlsBar
from .dialog import BoutContinuumDialog
from .grid_panel import ContinuumGridPanel
from .playback_bar import ContinuumPlaybackBar
from .playback_controller import PlaybackController
from .relabel_controller import RelabelController
from .row_tab import VerticalRowTab
from .theme import build_behavior_colors, continuum_stylesheet, quiet_class_color
from .tile_widget import BoutTileWidget
from .worker_coordinator import ContinuumWorkerCoordinator
from .workers import ContinuumClipWorker, ContinuumCohortWorker

__all__ = [
    "BoutContinuumDialog",
    "BoutTileWidget",
    "ContinuumClipWorker",
    "ContinuumCohortWorker",
    "ContinuumControlsBar",
    "ContinuumGridPanel",
    "ContinuumPlaybackBar",
    "ContinuumWorkerCoordinator",
    "PlaybackController",
    "RelabelController",
    "VerticalRowTab",
    "build_behavior_colors",
    "continuum_stylesheet",
    "quiet_class_color",
]
