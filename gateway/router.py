"""Replica selection, admission control and circuit breaking for one model.

* Least-loaded by "power of two choices": pick two random eligible replicas, take the one with fewer
  in-flight requests. Nearly as good as scanning for the global minimum, and it avoids every gateway
  instance stampeding the same "least loaded" replica at once.
* Admission control: each replica takes at most ``max_inflight`` requests from this process. When all are
  full, a request waits (bounded by ``queue_timeout``) for a slot, then gets a 503. Queueing here instead
  of on the GPU keeps the replicas inside the batch size they were tuned for.
* Circuit breaker per replica: ``threshold`` consecutive failures open it; after ``cooldown`` one probe
  request is let through (half-open); success closes it, failure re-opens it.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from gateway.metrics import Metrics

CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"


class NoCapacity(Exception):
    """Every healthy replica is at its in-flight limit and none freed up in time."""


class NoHealthyReplica(Exception):
    """Every replica's circuit is open (or was already tried for this request)."""


@dataclass(eq=False)
class Replica:
    url: str
    max_inflight: int
    inflight: int = 0
    consecutive_failures: int = 0
    state: str = CLOSED
    opened_at: float = field(default=0.0)


class ReplicaPool:
    def __init__(
        self,
        model: str,
        urls: list[str],
        *,
        max_inflight: int,
        failure_threshold: int,
        cooldown_s: float,
        metrics: Metrics | None = None,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        if not urls:
            raise ValueError(f"model {model!r} has no replicas")
        self.model = model
        self.replicas = [Replica(u.rstrip("/"), max_inflight) for u in urls]
        self._threshold = failure_threshold
        self._cooldown = cooldown_s
        self._metrics = metrics
        self._clock = clock
        self._rng = rng or random.Random()
        self._cond = asyncio.Condition()
        for r in self.replicas:
            self._publish(r)

    # -- selection ---------------------------------------------------------------------------------------

    def _cooled_down(self, r: Replica) -> bool:
        return self._clock() - r.opened_at >= self._cooldown

    def _eligible(self, r: Replica) -> bool:
        if r.state == CLOSED:
            return r.inflight < r.max_inflight
        # Open or half-open: allow exactly one probe at a time, and only after the cooldown.
        return r.inflight == 0 and self._cooled_down(r)

    def _any_healthy(self, exclude: frozenset[str]) -> bool:
        return any(
            r.url not in exclude and (r.state == CLOSED or self._cooled_down(r)) for r in self.replicas
        )

    def _pick(self, exclude: frozenset[str]) -> Replica | None:
        candidates = [r for r in self.replicas if r.url not in exclude and self._eligible(r)]
        if not candidates:
            return None
        if len(candidates) == 1:
            chosen = candidates[0]
        else:
            a, b = self._rng.sample(candidates, 2)
            chosen = a if a.inflight <= b.inflight else b
        if chosen.state != CLOSED:
            chosen.state = HALF_OPEN
        return chosen

    async def acquire(self, timeout_s: float, exclude: frozenset[str] = frozenset()) -> Replica:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        async with self._cond:
            while True:
                if not self._any_healthy(exclude):
                    raise NoHealthyReplica(self.model)
                replica = self._pick(exclude)
                if replica is not None:
                    replica.inflight += 1
                    self._publish(replica)
                    return replica
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise NoCapacity(self.model)
                try:
                    # Woken by release(); also re-checks periodically so a cooled-down breaker is noticed.
                    await asyncio.wait_for(self._cond.wait(), min(remaining, 0.25))
                except TimeoutError:
                    pass

    async def release(self, replica: Replica, ok: bool) -> None:
        async with self._cond:
            replica.inflight -= 1
            if ok:
                replica.consecutive_failures = 0
                replica.state = CLOSED
            else:
                replica.consecutive_failures += 1
                if replica.state == HALF_OPEN or replica.consecutive_failures >= self._threshold:
                    replica.state = OPEN
                    replica.opened_at = self._clock()
            self._publish(replica)
            self._cond.notify()

    def _publish(self, r: Replica) -> None:
        if self._metrics is None:
            return
        self._metrics.replica_inflight.labels(self.model, r.url).set(r.inflight)
        self._metrics.replica_breaker_open.labels(self.model, r.url).set(0 if r.state == CLOSED else 1)
