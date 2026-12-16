"""Lockstep playback timer controller for Bout-Visualizer (BV)."""

from __future__ import annotations

import logging

from PySide6 import QtCore

from .playback_bar import DEFAULT_PLAYBACK_SPEED

logger = logging.getLogger(__name__)

_DEFAULT_CONTEXT_SEC = 0.2
_PLAYBACK_TICK_MS = 33
_MAX_TICK_DT_SEC = 0.1
_FALLBACK_REF_FPS = 30.0


class PlaybackController(QtCore.QObject):
    """Manage lockstep playback timer, frame stepping, scrubbing, and physical bounds."""

    offset_changed = QtCore.Signal(float)
    playing_changed = QtCore.Signal(bool)

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        """Initialize the playback timer at 0.25x default slow motion.

        Args:
            parent: Optional Qt parent object.
        """
        super().__init__(parent)
        self._playing = True
        self._speed = DEFAULT_PLAYBACK_SPEED
        self._offset_sec = 0.0
        self._min_rel_sec = -_DEFAULT_CONTEXT_SEC
        self._max_rel_sec = _DEFAULT_CONTEXT_SEC
        self._has_buffers = False

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(_PLAYBACK_TICK_MS)
        self._timer.timeout.connect(self._on_tick)
        self._elapsed = QtCore.QElapsedTimer()

    @property
    def is_playing(self) -> bool:
        """Return ``True`` when lockstep playback is active."""
        return self._playing

    @property
    def offset_sec(self) -> float:
        """Current playback timestamp relative to bout anchor in seconds."""
        return self._offset_sec

    @property
    def min_rel_sec(self) -> float:
        """Earliest relative timestamp in the active tile set."""
        return self._min_rel_sec

    @property
    def max_rel_sec(self) -> float:
        """Latest relative timestamp in the active tile set."""
        return self._max_rel_sec

    @property
    def is_timer_active(self) -> bool:
        """Return ``True`` while the periodic playback timer is ticking."""
        return self._timer.isActive()

    def set_bounds(self, min_rel_sec: float, max_rel_sec: float) -> None:
        """Update shared physical time bounds without resetting playhead.

        Args:
            min_rel_sec: Earliest relative timestamp in seconds.
            max_rel_sec: Latest relative timestamp in seconds.
        """
        self._min_rel_sec = float(min_rel_sec)
        self._max_rel_sec = max(self._min_rel_sec, float(max_rel_sec))

    def bind_active_buffers(
        self,
        *,
        has_buffers: bool,
        min_rel_sec: float,
        max_rel_sec: float,
    ) -> None:
        """Reset playhead to start of active loop and start/stop timer cleanly.

        Args:
            has_buffers: Whether at least one tile buffer is active.
            min_rel_sec: Shared start offset in seconds.
            max_rel_sec: Shared end offset in seconds.
        """
        self._has_buffers = bool(has_buffers)
        self.set_bounds(min_rel_sec, max_rel_sec)
        self._offset_sec = self._min_rel_sec
        self.offset_changed.emit(self._offset_sec)
        if self._has_buffers and self._playing:
            self._elapsed.restart()
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()

    def pause(self) -> None:
        """Stop playback timer without modifying ``_playing`` intent when empty."""
        self._timer.stop()

    def toggle_play(self) -> None:
        """Toggle between playing and paused and update timer state."""
        self._playing = not self._playing
        self.playing_changed.emit(self._playing)
        if self._playing and self._has_buffers:
            self._elapsed.restart()
            self._timer.start()
        else:
            self._timer.stop()

    def set_speed(self, speed: float) -> None:
        """Apply playback multiplier (e.g. ``0.25x`` or ``1.0x``).

        Args:
            speed: Playback rate multiplier clamped to at least ``0.05``.
        """
        self._speed = max(0.05, float(speed))

    def step_frames(self, delta_frames: int, *, ref_fps: float | None = None) -> None:
        """Pause playback and step by ``delta_frames`` at ``ref_fps``.

        Args:
            delta_frames: Signed frame delta to advance or rewind.
            ref_fps: Optional reference frame rate used to convert frames to seconds.
        """
        if self._playing:
            self.toggle_play()
        eff_fps = max(float(ref_fps) if ref_fps is not None else _FALLBACK_REF_FPS, 1.0)
        new_offset = self._offset_sec + (float(delta_frames) / eff_fps)
        self._offset_sec = min(max(new_offset, self._min_rel_sec), self._max_rel_sec)
        self.offset_changed.emit(self._offset_sec)

    def scrub_fraction(self, frac: float) -> None:
        """Pause playback and jump to normalized position ``frac`` in ``[0, 1]``.

        Args:
            frac: Normalized scrubber position between ``0.0`` and ``1.0``.
        """
        if self._playing:
            self.toggle_play()
        clamped = min(max(float(frac), 0.0), 1.0)
        span = self._max_rel_sec - self._min_rel_sec
        self._offset_sec = self._min_rel_sec + clamped * span
        self.offset_changed.emit(self._offset_sec)

    def shutdown(self) -> None:
        """Stop timer cleanly on window close."""
        self._has_buffers = False
        self._timer.stop()

    def _on_tick(self) -> None:
        """Advance playback offset using clamped wall-clock elapsed delta."""
        if not self._playing or not self._has_buffers:
            return
        dt_sec = min(max(self._elapsed.restart() / 1000.0, 0.0), _MAX_TICK_DT_SEC)
        self._offset_sec += dt_sec * self._speed
        if self._offset_sec > self._max_rel_sec:
            self._offset_sec = self._min_rel_sec
        self.offset_changed.emit(self._offset_sec)
