"""Background QRunnable workers for Bout-Visualizer cohort loading and clip extraction."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6 import QtCore

from jabs.continuum.clip_cache import ClipBufferCache
from jabs.continuum.clip_extractor import extract_tile_buffers
from jabs.continuum.cohort import load_cohort_bundle
from jabs.continuum.models import (
    AlignmentMode,
    BufferWindowConfig,
    CohortScope,
    ContinuumCohortBundle,
    ContinuumSample,
    TemporalSyncMode,
    TileFrameBuffer,
)

if TYPE_CHECKING:
    from jabs.project import Project

logger = logging.getLogger(__name__)


def _safe_emit(signal: QtCore.SignalInstance, *args: object) -> None:
    """Emit a Qt signal while ignoring destroyed-QObject RuntimeErrors on teardown."""
    try:
        signal.emit(*args)
    except RuntimeError:
        return


class ContinuumCohortSignals(QtCore.QObject):
    """Signals emitted by :class:`ContinuumCohortWorker`."""

    progress = QtCore.Signal(int, str, int, int)
    finished = QtCore.Signal(int, object)
    error = QtCore.Signal(int, str)
    cancelled = QtCore.Signal(int)


class ContinuumClipSignals(QtCore.QObject):
    """Signals emitted by :class:`ContinuumClipWorker`."""

    progress = QtCore.Signal(int, int, int, object)
    finished = QtCore.Signal(int, object)
    error = QtCore.Signal(int, str)
    cancelled = QtCore.Signal(int)


class ContinuumCohortWorker(QtCore.QRunnable):
    """Background worker that loads a scope-cached BALE ``ContinuumCohortBundle``."""

    def __init__(
        self,
        request_id: int,
        project: Project,
        scope: CohortScope,
        behavior: str | None,
        cancel_event: threading.Event,
    ) -> None:
        """Initialize the cohort bundle loading runnable.

        Args:
            request_id: Monotonic request identifier used to discard stale completions.
            project: Loaded JABS ``Project`` instance.
            scope: Cohort provenance scope (``"labeled_only"``, ``"preds_only"``,
                ``"labeled_and_preds"``, or ``"bookmarks"``).
            behavior: Optional target behavior name for binary projects.
            cancel_event: Shared cancellation flag checked before and after I/O.
        """
        super().__init__()
        self.setAutoDelete(False)
        self.request_id = int(request_id)
        self._project = project
        self._scope = scope
        self._behavior = behavior
        self._cancel_event = cancel_event
        self._started = threading.Event()
        self.signals = ContinuumCohortSignals()

    @property
    def has_started(self) -> bool:
        """Whether ``run()`` has begun executing on a worker thread."""
        return self._started.is_set()

    def _emit_progress(self, stage: str, done: int, total: int) -> None:
        """Forward cohort load stage progress unless cancellation has fired."""
        if self._cancel_event.is_set():
            return
        _safe_emit(self.signals.progress, self.request_id, stage, int(done), int(total))

    def run(self) -> None:
        """Execute cohort bundle construction and emit ``finished``, ``cancelled``, or ``error``."""
        self._started.set()
        if self._cancel_event.is_set():
            _safe_emit(self.signals.cancelled, self.request_id)
            return
        try:
            bundle: ContinuumCohortBundle = load_cohort_bundle(
                self._project,
                scope=self._scope,
                behavior=self._behavior,
                cancel_check=self._cancel_event.is_set,
                on_progress=self._emit_progress,
            )
        except Exception as exc:
            logger.exception("Bout-Visualizer cohort load failed for request %s", self.request_id)
            _safe_emit(self.signals.error, self.request_id, str(exc))
            return

        if self._cancel_event.is_set():
            _safe_emit(self.signals.cancelled, self.request_id)
            return
        _safe_emit(self.signals.finished, self.request_id, bundle)


class ContinuumClipWorker(QtCore.QRunnable):
    """Background worker that extracts egocentric and arena-context frame buffers."""

    def __init__(
        self,
        request_id: int,
        project: Project,
        samples: list[ContinuumSample],
        alignment_mode: AlignmentMode,
        sync_mode: TemporalSyncMode,
        window_cfg: BufferWindowConfig,
        clip_cache: ClipBufferCache,
        cancel_event: threading.Event,
        *,
        on_progress: Callable[[int, int, list[TileFrameBuffer]], None] | None = None,
    ) -> None:
        """Initialize the clip extraction runnable.

        Args:
            request_id: Monotonic request identifier used to discard stale completions.
            project: Loaded JABS ``Project`` instance.
            samples: Ordered list of ``ContinuumSample`` tiles to extract.
            alignment_mode: ``"onset_12h"`` or ``"spine_locked"``.
            sync_mode: ``"peak_motion"`` or ``"onset"``.
            window_cfg: Pre- and post-bout context buffer configuration in seconds.
            clip_cache: Shared LRU ``ClipBufferCache`` instance.
            cancel_event: Shared cancellation flag checked between video decodes.
            on_progress: Optional custom batch progress handler.
        """
        super().__init__()
        self.setAutoDelete(False)
        self.request_id = int(request_id)
        self._project = project
        self._samples = list(samples)
        self._alignment_mode: AlignmentMode = alignment_mode
        self._sync_mode: TemporalSyncMode = sync_mode
        self._window_cfg = window_cfg
        self._clip_cache = clip_cache
        self._cancel_event = cancel_event
        self._on_progress = on_progress
        self._started = threading.Event()
        self.signals = ContinuumClipSignals()

    @property
    def has_started(self) -> bool:
        """Whether ``run()`` has begun executing on a worker thread."""
        return self._started.is_set()

    def _emit_batch_progress(self, done: int, total: int, batch: list[TileFrameBuffer]) -> None:
        """Forward completed video decode batch to custom callback or Qt progress signal."""
        if self._cancel_event.is_set():
            return
        if self._on_progress is not None:
            self._on_progress(done, total, batch)
        _safe_emit(self.signals.progress, self.request_id, done, total, batch)

    def run(self) -> None:
        """Extract frame buffers on the worker thread and emit results safely."""
        self._started.set()
        if self._cancel_event.is_set():
            _safe_emit(self.signals.cancelled, self.request_id)
            return
        try:
            buffers: list[TileFrameBuffer] = extract_tile_buffers(
                self._project,
                self._samples,
                alignment_mode=self._alignment_mode,
                sync_mode=self._sync_mode,
                window_config=self._window_cfg,
                clip_cache=self._clip_cache,
                equalize_window=True,
                on_batch_ready=self._emit_batch_progress,
                cancel_check=self._cancel_event.is_set,
            )
        except Exception as exc:
            logger.exception("Bout-Visualizer clip load failed for request %s", self.request_id)
            _safe_emit(self.signals.error, self.request_id, str(exc))
            return

        if self._cancel_event.is_set():
            _safe_emit(self.signals.cancelled, self.request_id)
            return
        _safe_emit(self.signals.finished, self.request_id, buffers)
