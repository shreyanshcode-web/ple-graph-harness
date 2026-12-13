"""Asynchronous batched graph memory updater with graceful deadline draining.

Adapted from the ZepGraphMemoryUpdater pattern in the reference project, running
100% locally against LocalTemporalGraph so it survives isolated PLE Stage 2 containers.
"""

from __future__ import annotations

import threading
import time
import uuid
from queue import Empty, Queue
from typing import Dict, List, Optional

from .graph_engine import LocalTemporalGraph
from .models import EngineeringEpisode, utc_now_iso
from .ontology import EngineeringFactExtractor


class DrainDeadlineExceeded(TimeoutError):
    """Raised if background episode ingestion exceeds drain timeout (e.g. during cancel)."""

    def __init__(self, processed_count: int) -> None:
        super().__init__(f"GraphMemoryUpdater drain deadline exceeded after {processed_count} items")
        self.processed_count = processed_count


class GraphMemoryUpdater:
    """Queues agent actions/observations and flushes them in batches into LocalTemporalGraph."""

    def __init__(
        self,
        graph: LocalTemporalGraph,
        *,
        batch_size: int = 5,
        flush_interval_sec: float = 0.25,
        default_model_api: str = "global",
    ) -> None:
        self.graph = graph
        self.batch_size = max(1, batch_size)
        self.flush_interval_sec = flush_interval_sec
        self.default_model_api = default_model_api
        self._queue: Queue[EngineeringEpisode] = Queue()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._processed_count = 0
        self._stats_lock = threading.Lock()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def record_observation(
        self,
        *,
        action_type: str,
        source_ref: str,
        content: str,
        discipline: Optional[str] = None,
        model_api: Optional[str] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> str:
        """Enqueue a structured engineering observation for background graph & vector DB indexing."""
        ep_id = str(uuid.uuid4())
        inferred_disc = discipline or EngineeringFactExtractor.infer_discipline(source_ref, content)
        episode = EngineeringEpisode(
            episode_id=ep_id,
            discipline=inferred_disc,
            action_type=action_type,
            source_ref=source_ref,
            content=content,
            model_api=(model_api or self.default_model_api or "global"),
            timestamp=utc_now_iso(),
            metadata=dict(metadata or {}),
        )
        self._queue.put(episode)
        return ep_id

    def flush_now(self, max_items: int = 100) -> int:
        """Synchronously process queued episodes (useful for deterministic tests or final sync)."""
        batch: List[EngineeringEpisode] = []
        while len(batch) < max_items:
            try:
                batch.append(self._queue.get_nowait())
            except Empty:
                break

        for ep in batch:
            try:
                self.graph.add_episode(ep)
                with self._stats_lock:
                    self._processed_count += 1
            finally:
                self._queue.task_done()
        return len(batch)

    def drain_and_stop(self, timeout_sec: float = 4.0) -> int:
        """Flush remaining queued memories before shutdown/cancel within PLE grace period."""
        deadline = time.monotonic() + timeout_sec
        self._stop_event.set()
        while not self._queue.empty():
            if time.monotonic() > deadline:
                raise DrainDeadlineExceeded(self._processed_count)
            self.flush_now(max_items=self.batch_size)
        if self._thread is not None:
            remaining = max(0.1, deadline - time.monotonic())
            self._thread.join(timeout=remaining)
        return self._processed_count

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            flushed = self.flush_now(max_items=self.batch_size)
            if flushed == 0:
                self._stop_event.wait(self.flush_interval_sec)
