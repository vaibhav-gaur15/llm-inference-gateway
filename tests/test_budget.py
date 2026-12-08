import fakeredis
import pytest
from redis.asyncio import Redis

from gateway.auth import Tenant
from gateway.budget import TokenBudget
from gateway.metrics import Metrics

TENANT = Tenant(id=1, name="acme", tpm_limit=6000)  # refills at 100 tokens/s


@pytest.fixture
def budget():
    return TokenBudget(fakeredis.aioredis.FakeRedis(), Metrics())


async def test_allows_until_exhausted_then_rejects_with_retry_after(budget):
    assert (await budget.reserve(TENANT, 4000)).allowed
    assert (await budget.reserve(TENANT, 1900)).allowed
    denied = await budget.reserve(TENANT, 1000)
    assert not denied.allowed
    # ~900 tokens short at 100 tokens/s -> about 9 seconds
    assert 8.5 <= denied.retry_after_s <= 9.5


async def test_refund_returns_unused_tokens_capped_at_capacity(budget):
    await budget.reserve(TENANT, 6000)
    assert not (await budget.reserve(TENANT, 500)).allowed
    await budget.refund(TENANT, 1000)
    assert (await budget.reserve(TENANT, 500)).allowed
    await budget.refund(TENANT, 10**9)
    r = await budget.reserve(TENANT, 1)
    assert r.remaining <= TENANT.tpm_limit


async def test_tenants_have_separate_buckets(budget):
    other = Tenant(id=2, name="other", tpm_limit=6000)
    await budget.reserve(TENANT, 6000)
    assert (await budget.reserve(other, 6000)).allowed


async def test_fails_open_when_redis_is_down():
    metrics = Metrics()
    dead = Redis(host="127.0.0.1", port=1, socket_connect_timeout=0.1, socket_timeout=0.1)
    budget = TokenBudget(dead, metrics)
    r = await budget.reserve(TENANT, 100)
    assert r.allowed and r.fail_open
    assert metrics.budget_fail_open._value.get() == 1
    await budget.refund(TENANT, 50)  # must not raise
