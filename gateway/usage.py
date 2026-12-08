"""Usage metering: one row per request, written to Postgres off the request path.

Requests put a record on a bounded in-memory queue (never blocks, never waits on the database). A background
task flushes the queue every ``flush_interval`` with COPY, which inserts thousands of rows per round trip.

Trade-off: records still in the queue are lost if the process is killed hard (a clean shutdown flushes them).
If usage drives billing at scale, the next step is a durable log (Redis Streams or Kafka) between the
gateway and the database.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import datetime
from typing import NamedTuple, Protocol

import asyncpg

from gateway.metrics import Metrics

log = logging.getLogger(__name__)

COLUMNS = (
    "tenant_id",
    "model",
    "prompt_tokens",
    "completion_tokens",
    "status",
    "latency_ms",
    "ttft_ms",
    "created_at",
)


class UsageRecord(NamedTuple):
    tenant_id: int
    model: str
    prompt_tokens: int
    completion_tokens: int
    status: str
    latency_ms: int
    ttft_ms: int | None
    created_at: datetime


class UsageSink(Protocol):
    def record(self, rec: UsageRecord) -> None: ...
    async def start(self) -> None: ...
    async def stop(self) -> None: ...


class InMemoryUsageSink:
    def __init__(self) -> None:
        self.records: list[UsageRecord] = []

    def record(self, rec: UsageRecord) -> None:
        self.records.append(rec)

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass


class PostgresUsageWriter:
    _BATCH = 5_000

    def __init__(
        self, pool: asyncpg.Pool, metrics: Metrics, flush_interval_s: float = 1.0, max_queue: int = 10_000
    ) -> None:
        self._pool = pool
        self._metrics = metrics
        self._interval = flush_interval_s
        self._queue: asyncio.Queue[UsageRecord] = asyncio.Queue(maxsize=max_queue)
        self._task: asyncio.Task | None = None

    def record(self, rec: UsageRecord) -> None:
        try:
            self._queue.put_nowait(rec)
        except asyncio.QueueFull:
            # The database has fallen far behind. Dropping keeps memory bounded and requests fast.
            self._metrics.usage_dropped.inc()

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="usage-writer")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        while not self._queue.empty():
            if not await self.flush():
                break

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self._interval)
            await self.flush()

    async def flush(self) -> bool:
        rows: list[UsageRecord] = []
        while not self._queue.empty() and len(rows) < self._BATCH:
            rows.append(self._queue.get_nowait())
        if not rows:
            return True
        try:
            await self._pool.copy_records_to_table("usage_records", records=rows, columns=COLUMNS)
            return True
        except (asyncpg.PostgresError, OSError) as exc:
            log.error("usage flush of %d rows failed: %s", len(rows), exc)
            # Put rows back for the next flush, as far as the queue has room.
            for rec in rows:
                self.record(rec)
            return False
