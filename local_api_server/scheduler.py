# local_api_server/scheduler.py
"""Async FIFO Request Queue (asyncio.Queue), Round-Robin slot dispatch, per-slot asyncio.Lock
with mandatory 2-second post-request cooldown, and request_id idempotency cache."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Generic, Optional, Tuple, TypeVar

logger = logging.getLogger("local_api_server.scheduler")

T = TypeVar("T")


@dataclass
class _CacheEntry:
    value: Any
    created_at: float


class IdempotencyCache:
    """In-memory `request_id` idempotency cache supporting both completed-response caching
    and concurrent in-flight request deduplication (prevents re-execution and double-queuing)."""

    def __init__(self, ttl_seconds: float = 3600.0, max_entries: int = 2048) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._lock = asyncio.Lock()
        self._completed: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._inflight: Dict[str, asyncio.Future[Any]] = {}
        self._hits: int = 0
        self._dedup_hits: int = 0

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def dedup_hits(self) -> int:
        return self._dedup_hits

    @property
    def size(self) -> int:
        return len(self._completed)

    def _evict_expired(self, now: float) -> None:
        expired_keys = [
            key
            for key, entry in self._completed.items()
            if (now - entry.created_at) >= self.ttl_seconds
        ]
        for key in expired_keys:
            self._completed.pop(key, None)
        while len(self._completed) > self.max_entries:
            self._completed.popitem(last=False)

    async def get_or_execute(
        self,
        request_id: Optional[str],
        coro_factory: Callable[[], Awaitable[T]],
    ) -> Tuple[T, bool]:
        """Return `(result, was_cached)`.

        - If `request_id` is None/empty, executes `coro_factory()` directly.
        - If `request_id` is in completed cache (within TTL), returns cached result immediately.
        - If `request_id` is currently in-flight, awaits the shared future without double-queuing.
        - On failure, clears the in-flight entry so subsequent retries can succeed.
        """
        key = (request_id or "").strip()
        if not key:
            return await coro_factory(), False

        loop = asyncio.get_running_loop()
        shared_future: Optional[asyncio.Future[Any]] = None
        is_owner = False

        async with self._lock:
            now = time.monotonic()
            self._evict_expired(now)

            cached = self._completed.get(key)
            if cached is not None:
                self._completed.move_to_end(key)
                self._hits += 1
                return cached.value, True

            existing = self._inflight.get(key)
            if existing is not None:
                self._dedup_hits += 1
                shared_future = existing
            else:
                shared_future = loop.create_future()
                self._inflight[key] = shared_future
                is_owner = True

        if not is_owner:
            result = await asyncio.shield(shared_future)
            return result, True

        try:
            result = await coro_factory()
        except BaseException as exc:
            async with self._lock:
                self._inflight.pop(key, None)
            if not shared_future.done():
                shared_future.set_exception(exc)
            raise

        async with self._lock:
            self._inflight.pop(key, None)
            self._completed[key] = _CacheEntry(value=result, created_at=time.monotonic())
            self._evict_expired(time.monotonic())

        if not shared_future.done():
            shared_future.set_result(result)
        return result, False

    def snapshot(self) -> Dict[str, Any]:
        return {
            "cached_entries": len(self._completed),
            "inflight_entries": len(self._inflight),
            "cache_hits": self._hits,
            "inflight_dedup_hits": self._dedup_hits,
        }


@dataclass
class QueuedJob(Generic[T]):
    """Single item placed into the async FIFO request queue."""

    sequence: int
    requested_slot_id: Optional[str]
    runner: Callable[[str], Awaitable[T]]
    future: asyncio.Future[T]
    enqueued_at: float = field(default_factory=time.monotonic)


class AsyncFIFOScheduler:
    """Strict FIFO `asyncio.Queue` dispatcher paired with a Round-Robin idle-slot selector,
    per-slot `asyncio.Lock` serialization, and mandatory 2-second post-request cooldown."""

    def __init__(
        self,
        slot_ids: Tuple[str, ...],
        select_idle_slot: Callable[[Optional[str], set[str]], Tuple[Optional[str], Optional[float], Optional[Exception]]],
        post_request_cooldown_seconds: float = 2.0,
    ) -> None:
        self.slot_ids = slot_ids
        self._select_idle_slot = select_idle_slot
        self.post_request_cooldown_seconds = max(0.0, float(post_request_cooldown_seconds))

        self._queue: asyncio.Queue[QueuedJob[Any]] = asyncio.Queue()
        self._slot_locks: Dict[str, asyncio.Lock] = {sid: asyncio.Lock() for sid in slot_ids}
        self._busy_slots: set[str] = set()
        self._cooldown_until: Dict[str, float] = {sid: 0.0 for sid in slot_ids}
        self._slot_available_event = asyncio.Event()
        self._slot_available_event.set()

        self._dispatcher_task: Optional[asyncio.Task[None]] = None
        self._active_worker_tasks: set[asyncio.Task[None]] = set()
        self._sequence: int = 0
        self._dispatched_count: int = 0
        self._running: bool = False

    def slot_lock(self, slot_id: str) -> asyncio.Lock:
        return self._slot_locks[slot_id]

    def is_slot_busy(self, slot_id: str) -> bool:
        return slot_id in self._busy_slots or self._slot_locks[slot_id].locked()

    def slot_post_cooldown_remaining(self, slot_id: str, now: Optional[float] = None) -> float:
        t = time.monotonic() if now is None else now
        return max(0.0, self._cooldown_until.get(slot_id, 0.0) - t)

    def notify_slot_ready(self) -> None:
        self._slot_available_event.set()

    def ensure_started(self) -> None:
        if self._dispatcher_task is None or self._dispatcher_task.done():
            self._running = True
            self._dispatcher_task = asyncio.create_task(
                self._dispatch_loop(),
                name="local_api_fifo_dispatcher",
            )

    async def stop(self) -> None:
        self._running = False
        self._slot_available_event.set()
        if self._dispatcher_task is not None and not self._dispatcher_task.done():
            self._dispatcher_task.cancel()
            try:
                await self._dispatcher_task
            except asyncio.CancelledError:
                pass
        self._dispatcher_task = None

        for task in list(self._active_worker_tasks):
            if not task.done():
                task.cancel()
        if self._active_worker_tasks:
            await asyncio.gather(*self._active_worker_tasks, return_exceptions=True)
        self._active_worker_tasks.clear()

        while not self._queue.empty():
            try:
                job = self._queue.get_nowait()
                if not job.future.done():
                    job.future.set_exception(RuntimeError("FIFO scheduler stopped before job executed."))
                self._queue.task_done()
            except asyncio.QueueEmpty:
                break

    async def submit(
        self,
        runner: Callable[[str], Awaitable[T]],
        requested_slot_id: Optional[str] = None,
    ) -> T:
        """Enqueue a job into the FIFO queue and await its completion."""
        self.ensure_started()
        loop = asyncio.get_running_loop()
        self._sequence += 1
        fut: asyncio.Future[T] = loop.create_future()
        job = QueuedJob(
            sequence=self._sequence,
            requested_slot_id=requested_slot_id,
            runner=runner,
            future=fut,
        )
        await self._queue.put(job)
        self._slot_available_event.set()
        return await fut

    async def _dispatch_loop(self) -> None:
        """Dequeue jobs in strict FIFO order and dispatch each to the next idle Round-Robin slot."""
        while self._running:
            job = await self._queue.get()
            try:
                if job.future.cancelled():
                    continue

                while self._running:
                    slot_id, wait_seconds, fatal_error = self._select_idle_slot(
                        job.requested_slot_id,
                        self._busy_slots,
                    )
                    if fatal_error is not None:
                        if not job.future.done():
                            job.future.set_exception(fatal_error)
                        break

                    if slot_id is not None:
                        self._busy_slots.add(slot_id)
                        self._dispatched_count += 1
                        worker = asyncio.create_task(
                            self._execute_on_slot(slot_id, job),
                            name=f"slot_worker_{slot_id}_{job.sequence}",
                        )
                        self._active_worker_tasks.add(worker)
                        worker.add_done_callback(self._active_worker_tasks.discard)
                        break

                    # No slot is idle right now — wait until a slot finishes its 2s cooldown or signal arrives
                    self._slot_available_event.clear()
                    sleep_time = min(max(0.02, wait_seconds if wait_seconds is not None else 0.25), 1.0)
                    try:
                        await asyncio.wait_for(self._slot_available_event.wait(), timeout=sleep_time)
                    except asyncio.TimeoutError:
                        pass
            except asyncio.CancelledError:
                if not job.future.done():
                    job.future.cancel()
                raise
            except Exception as exc:
                if not job.future.done():
                    job.future.set_exception(exc)
            finally:
                self._queue.task_done()

    async def _execute_on_slot(self, slot_id: str, job: QueuedJob[Any]) -> None:
        """Hold per-slot `asyncio.Lock`, execute one request, enforce mandatory 2-second cooldown,
        then return the slot to the idle pool."""
        lock = self._slot_locks[slot_id]
        try:
            async with lock:
                try:
                    result = await job.runner(slot_id)
                    if not job.future.done():
                        job.future.set_result(result)
                except BaseException as exc:
                    if not job.future.done():
                        job.future.set_exception(exc)
                finally:
                    # Mandatory post-request cooldown before returning this slot to the idle pool
                    if self.post_request_cooldown_seconds > 0 and self._running:
                        self._cooldown_until[slot_id] = time.monotonic() + self.post_request_cooldown_seconds
                        try:
                            await asyncio.sleep(self.post_request_cooldown_seconds)
                        except asyncio.CancelledError:
                            pass
                        finally:
                            self._cooldown_until[slot_id] = 0.0
        finally:
            self._busy_slots.discard(slot_id)
            self._slot_available_event.set()

    def snapshot(self) -> Dict[str, Any]:
        return {
            "queued_requests": self._queue.qsize(),
            "busy_slots": sorted(self._busy_slots),
            "dispatched_total": self._dispatched_count,
            "post_request_cooldown_seconds": self.post_request_cooldown_seconds,
        }
