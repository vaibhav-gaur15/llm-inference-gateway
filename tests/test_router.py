import asyncio
import random

import pytest

from gateway.router import CLOSED, HALF_OPEN, OPEN, NoCapacity, NoHealthyReplica, ReplicaPool


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make_pool(n=2, max_inflight=4, threshold=3, cooldown=10.0, clock=None):
    return ReplicaPool(
        "m",
        [f"http://r{i}" for i in range(n)],
        max_inflight=max_inflight,
        failure_threshold=threshold,
        cooldown_s=cooldown,
        clock=clock or FakeClock(),
        rng=random.Random(1),
    )


async def test_picks_the_less_loaded_of_two():
    pool = make_pool(n=2)
    busy, idle = pool.replicas
    busy.inflight = 3
    for _ in range(5):
        r = await pool.acquire(0.1)
        assert r is idle
        await pool.release(r, ok=True)


async def test_respects_max_inflight_then_times_out():
    pool = make_pool(n=1, max_inflight=2)
    await pool.acquire(0.1)
    await pool.acquire(0.1)
    with pytest.raises(NoCapacity):
        await pool.acquire(0.05)


async def test_waiting_request_gets_the_slot_that_frees_up():
    pool = make_pool(n=1, max_inflight=1)
    held = await pool.acquire(0.1)
    waiter = asyncio.create_task(pool.acquire(1.0))
    await asyncio.sleep(0.02)
    assert not waiter.done()
    await pool.release(held, ok=True)
    assert (await asyncio.wait_for(waiter, 0.5)) is held


async def test_breaker_opens_after_threshold_and_traffic_moves_away():
    clock = FakeClock()
    pool = make_pool(n=2, threshold=3, clock=clock)
    bad, good = pool.replicas
    for _ in range(3):
        bad.inflight += 1
        await pool.release(bad, ok=False)
    assert bad.state == OPEN
    for _ in range(5):
        r = await pool.acquire(0.1)
        assert r is good
        await pool.release(r, ok=True)


async def test_half_open_probe_success_closes_failure_reopens():
    clock = FakeClock()
    pool = make_pool(n=1, threshold=1, cooldown=10, clock=clock)
    (r,) = pool.replicas
    r.inflight = 1
    await pool.release(r, ok=False)
    assert r.state == OPEN

    with pytest.raises(NoHealthyReplica):  # still cooling down: fail fast, don't queue
        await pool.acquire(0.05)

    clock.now += 10
    probe = await pool.acquire(0.1)
    assert probe.state == HALF_OPEN
    with pytest.raises(NoCapacity):  # only one probe at a time
        await pool.acquire(0.05)
    await pool.release(probe, ok=False)
    assert r.state == OPEN  # failed probe re-opens immediately, no threshold

    clock.now += 10
    probe = await pool.acquire(0.1)
    await pool.release(probe, ok=True)
    assert r.state == CLOSED and r.consecutive_failures == 0


async def test_excluded_replicas_are_skipped():
    pool = make_pool(n=2)
    first = await pool.acquire(0.1)
    second = await pool.acquire(0.1, exclude=frozenset({first.url}))
    assert second is not first
    with pytest.raises(NoHealthyReplica):
        await pool.acquire(0.1, exclude=frozenset({first.url, second.url}))
