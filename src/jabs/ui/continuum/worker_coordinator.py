"""Thread-pool worker and BALE representation cache coordinator for Bout-Visualizer."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, TypeAlias

from PySide6 import QtCore

from jabs.continuum.clip_cache import ClipBufferCache
from jabs.continuum.models import (
    AlignmentMode,
    BufferWindowConfig,
    BvLensKey,
    CohortScope,
    ContinuumCohort,
    ContinuumCohortBundle,
    ContinuumSample,
    TemporalSyncMode,
    TileFrameBuffer,
)
from jabs.continuum.representation import build_representation_view, resolve_effective_lens

from .workers import ContinuumClipWorker, ContinuumCohortWorker

if TYPE_CHECKING:
    from jabs.project import Project

logger = logging.getLogger(__name__)
_ViewCacheKey: TypeAlias = tuple[CohortScope, BvLensKey, bool, bool]
_DRAINING_WORKERS: set[QtCore.QRunnable] = set()


class ContinuumWorkerCoordinator(QtCore.QObject):
    """Own QThreadPool workers, request IDs, scope bundles, and metric caches."""

    cohort_progress = QtCore.Signal(str, int, int)
    cohort_ready = QtCore.Signal(object)
    clips_progress = QtCore.Signal(int, int, object)
    clips_ready = QtCore.Signal(list)
    worker_error = QtCore.Signal(str)
    worker_cancelled = QtCore.Signal()

    def __init__(
        self,
        project: Project,
        clip_cache: ClipBufferCache,
        parent: QtCore.QObject | None = None,
    ) -> None:
        """Initialize the serialized worker coordinator and empty caches.

        Args:
            project: Active JABS ``Project`` instance.
            clip_cache: Shared LRU ``ClipBufferCache`` instance.
            parent: Optional Qt parent object.
        """
        super().__init__(parent)
        self._project = project
        self._clip_cache = clip_cache
        self._is_closing = False
        self._request_id = 0
        self._cancel_event: threading.Event | None = None
        self._active_workers: dict[int, QtCore.QRunnable] = {}
        self._bundle_cache: dict[CohortScope, ContinuumCohortBundle] = {}
        self._cohort_view_cache: dict[_ViewCacheKey, ContinuumCohort] = {}

        self._pool = QtCore.QThreadPool(self)
        self._pool.setMaxThreadCount(1)

    @property
    def request_id(self) -> int:
        """Monotonic counter of the latest active background request."""
        return self._request_id

    @property
    def active_worker_count(self) -> int:
        """Number of currently tracked background runnables."""
        return len(self._active_workers)

    def next_request_id(self) -> int:
        """Cancel any pending background task and advance the request counter.

        Returns:
            New monotonically increasing integer request ID.
        """
        self._request_id += 1
        if self._cancel_event is not None:
            self._cancel_event.set()
        self._cancel_event = threading.Event()
        return self._request_id

    def invalidate_cohort_cache(self, *, cancel_inflight: bool = True) -> None:
        """Clear cached scope bundles/views and supersede any active cohort load."""
        self._bundle_cache.clear()
        self._cohort_view_cache.clear()
        if cancel_inflight and isinstance(
            self._active_workers.get(self._request_id), ContinuumCohortWorker
        ):
            self.next_request_id()
            if not self._is_closing:
                self.worker_cancelled.emit()

    def _track_worker(
        self, req_id: int, worker: ContinuumCohortWorker | ContinuumClipWorker
    ) -> None:
        """Register an active runnable and release draining refs upon completion."""
        self._active_workers[req_id] = worker

        def _release_draining(*_args: object, w: QtCore.QRunnable = worker) -> None:
            """Drop draining reference once worker emits terminal signal."""
            _DRAINING_WORKERS.discard(w)

        worker.signals.finished.connect(_release_draining)
        worker.signals.error.connect(_release_draining)
        worker.signals.cancelled.connect(_release_draining)

    def start_cohort_load(
        self,
        scope: CohortScope,
        *,
        behavior: str | None = None,
        force_reload: bool = False,
    ) -> bool:
        """Load or serve from cache the ``ContinuumCohortBundle`` for ``scope``.

        Args:
            scope: Target bout provenance scope.
            behavior: Optional target behavior name for multi-behavior Binary projects.
            force_reload: When ``True``, bypass and clear all cached bundles.

        Returns:
            ``True`` when served immediately from cache, ``False`` if an async worker started.
        """
        if self._is_closing:
            return False
        if force_reload:
            self.invalidate_cohort_cache(cancel_inflight=False)
        req_id = self.next_request_id()
        cached = None if force_reload else self._bundle_cache.get(scope)
        if cached is not None:
            self.cohort_ready.emit(cached)
            return True

        assert self._cancel_event is not None
        worker = ContinuumCohortWorker(req_id, self._project, scope, behavior, self._cancel_event)
        worker.signals.progress.connect(self._on_cohort_worker_progress)
        worker.signals.finished.connect(self._on_cohort_worker_finished)
        worker.signals.error.connect(self._on_worker_error)
        worker.signals.cancelled.connect(self._on_worker_cancelled)
        self._track_worker(req_id, worker)
        self._pool.start(worker)
        return False

    def accept_bundle(self, scope: CohortScope, bundle: ContinuumCohortBundle) -> None:
        """Store ``bundle`` in the scope cache cleanly (clears stale derived views).

        Args:
            scope: Provenance scope key for ``bundle``.
            bundle: Computed ``ContinuumCohortBundle`` instance to cache.
        """
        for key in [k for k in self._cohort_view_cache if k[0] == scope]:
            self._cohort_view_cache.pop(key, None)
        self._bundle_cache[scope] = bundle

    def get_representation_cohort(
        self,
        bundle: ContinuumCohortBundle,
        *,
        lens_key: BvLensKey,
        need_tsne: bool,
        need_mds: bool,
    ) -> ContinuumCohort:
        """Return cached or freshly projected ``ContinuumCohort`` for the requested lens.

        Args:
            bundle: Pre-loaded ``ContinuumCohortBundle``.
            lens_key: Active BALE lens key.
            need_tsne: Whether 2D t-SNE coordinates must be present.
            need_mds: Whether 2D RF-proximity MDS coordinates must be present.

        Returns:
            ``ContinuumCohort`` matching the requested lens and requested embeddings.
        """
        eff_lens = resolve_effective_lens(
            lens_key, has_supervised_model=bundle.has_supervised_model
        )
        eff_mds = bool(need_mds and bundle.has_supervised_model)
        exact_key: _ViewCacheKey = (bundle.scope, eff_lens, bool(need_tsne), eff_mds)
        if exact_key in self._cohort_view_cache:
            return self._cohort_view_cache[exact_key]
        # Reuse a superset cache entry that already computed requested optional embeddings
        for (k_scope, k_lens, k_tsne, k_mds), cached in self._cohort_view_cache.items():
            if (
                k_scope == bundle.scope
                and k_lens == eff_lens
                and (not need_tsne or k_tsne)
                and (not eff_mds or k_mds)
            ):
                return cached

        _, cohort = build_representation_view(
            bundle,
            lens_key=eff_lens,
            compute_tsne=bool(need_tsne),
            compute_mds=eff_mds,
        )
        self._cohort_view_cache[exact_key] = cohort
        return cohort

    def start_clip_extraction(
        self,
        samples: list[ContinuumSample],
        *,
        alignment_mode: AlignmentMode,
        sync_mode: TemporalSyncMode,
        window_cfg: BufferWindowConfig,
    ) -> int:
        """Cancel prior clip tasks and launch background decode for ``samples``.

        Args:
            samples: Ordered list of ``ContinuumSample`` items to decode.
            alignment_mode: Egocentric alignment mode.
            sync_mode: Temporal alignment anchor mode.
            window_cfg: Pre- and post-bout context buffer configuration.

        Returns:
            New monotonic integer request ID tracking this background job.
        """
        req_id = self.next_request_id()
        assert self._cancel_event is not None
        worker = ContinuumClipWorker(
            req_id,
            self._project,
            samples,
            alignment_mode,
            sync_mode,
            window_cfg,
            self._clip_cache,
            self._cancel_event,
        )
        worker.signals.progress.connect(self._on_clip_worker_progress)
        worker.signals.finished.connect(self._on_clip_worker_finished)
        worker.signals.error.connect(self._on_worker_error)
        worker.signals.cancelled.connect(self._on_worker_cancelled)
        self._track_worker(req_id, worker)
        self._pool.start(worker)
        return req_id

    def shutdown(self) -> bool:
        """Cancel active workers, wait briefly for exit, and preserve draining refs if busy.

        Returns:
            ``True`` if all worker threads finished cleanly before timeout, else ``False``.
        """
        self._is_closing = True
        if self._cancel_event is not None:
            self._cancel_event.set()
        self._pool.clear()
        finished = bool(self._pool.waitForDone(2000))
        if finished:
            self._active_workers.clear()
        else:
            for worker in self._active_workers.values():
                if getattr(worker, "has_started", True):
                    _DRAINING_WORKERS.add(worker)
            self._active_workers.clear()
        self.invalidate_cohort_cache(cancel_inflight=False)
        return finished

    def _on_cohort_worker_progress(
        self, request_id: int, stage: str, done: int, total: int
    ) -> None:
        """Relay cohort loading progress only when ``request_id`` is still active."""
        if self._is_closing or request_id != self._request_id:
            return
        self.cohort_progress.emit(stage, done, total)

    def _on_cohort_worker_finished(self, request_id: int, bundle_obj: object) -> None:
        """Cache loaded cohort bundle and emit ``cohort_ready`` when request matches."""
        self._active_workers.pop(request_id, None)
        if (
            not self._is_closing
            and request_id == self._request_id
            and isinstance(bundle_obj, ContinuumCohortBundle)
        ):
            self.accept_bundle(bundle_obj.scope, bundle_obj)
            self.cohort_ready.emit(bundle_obj)

    def _on_clip_worker_progress(
        self, request_id: int, done: int, total: int, batch_obj: object
    ) -> None:
        """Relay incremental decoded clip batches when ``request_id`` is still active."""
        if self._is_closing or request_id != self._request_id:
            return
        raw = list(batch_obj) if isinstance(batch_obj, list) else []
        batch = [b for b in raw if isinstance(b, TileFrameBuffer)]
        self.clips_progress.emit(done, total, batch)

    def _on_clip_worker_finished(self, request_id: int, buffers_obj: object) -> None:
        """Relay completed clip buffers when ``request_id`` is still active."""
        self._active_workers.pop(request_id, None)
        if self._is_closing or request_id != self._request_id:
            return
        raw = list(buffers_obj) if isinstance(buffers_obj, list) else []
        buffers = [b for b in raw if isinstance(b, TileFrameBuffer)]
        self.clips_ready.emit(buffers)

    def _on_worker_error(self, request_id: int, message: str) -> None:
        """Emit worker error message only when ``request_id`` is still current."""
        self._active_workers.pop(request_id, None)
        if not self._is_closing and request_id == self._request_id:
            self.worker_error.emit(message)

    def _on_worker_cancelled(self, request_id: int) -> None:
        """Emit cancellation signal only when ``request_id`` is still current."""
        self._active_workers.pop(request_id, None)
        if not self._is_closing and request_id == self._request_id:
            self.worker_cancelled.emit()
