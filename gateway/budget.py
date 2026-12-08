"""Per-tenant token budget (tokens per minute), shared by every gateway instance through Redis.

Flow for one request:
  1. reserve  prompt_estimate + max_tokens  before calling a replica (the worst case it can cost);
  2. when the response ends, refund what was not used (max_tokens is a ceiling, answers are usually shorter).

Reserving the worst case up front is what stops a burst of long requests from overshooting the budget:
checking "tokens used so far" would let 100 concurrent requests all pass before any of them finished.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from redis.asyncio import Redis
from redis.exceptions import RedisError

from gateway.auth import Tenant
from gateway.metrics import Metrics

log = logging.getLogger(__name__)

# Token bucket. Capacity = one minute of budget, refilled continuously at tpm/60 per second.
# The clock is Redis's own TIME, so gateway instances with skewed clocks still agree.
_RESERVE = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local cost = tonumber(ARGV[3])
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local b = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(b[1]) or capacity
local ts = tonumber(b[2]) or now
tokens = math.min(capacity, tokens + (math.max(0, now - ts) / 1000.0) * rate)
local allowed = 0
local retry_ms = 0
if cost <= tokens then
  tokens = tokens - cost
  allowed = 1
else
  retry_ms = math.ceil((cost - tokens) / rate * 1000)
end
redis.call('HSET', key, 'tokens', tostring(tokens), 'ts', now)
redis.call('PEXPIRE', key, math.ceil(capacity / rate * 1000) + 1000)
return {allowed, retry_ms, tostring(tokens)}
"""

_REFUND = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local amount = tonumber(ARGV[2])
local tokens = tonumber(redis.call('HGET', key, 'tokens'))
if tokens then
  redis.call('HSET', key, 'tokens', tostring(math.min(capacity, tokens + amount)))
end
return 1
"""


@dataclass(frozen=True)
class Reservation:
    allowed: bool
    retry_after_s: float = 0.0
    remaining: float | None = None
    fail_open: bool = False


class TokenBudget:
    def __init__(self, redis: Redis, metrics: Metrics) -> None:
        self._redis = redis
        self._metrics = metrics
        self._reserve = redis.register_script(_RESERVE)
        self._refund = redis.register_script(_REFUND)

    @staticmethod
    def _key(tenant: Tenant) -> str:
        return f"gw:budget:{tenant.id}"

    async def reserve(self, tenant: Tenant, cost: int) -> Reservation:
        rate = tenant.tpm_limit / 60.0
        try:
            allowed, retry_ms, remaining = await self._reserve(
                keys=[self._key(tenant)], args=[tenant.tpm_limit, rate, cost]
            )
        except (RedisError, OSError) as exc:
            # Fail open: the budget protects shared capacity, but billing comes from usage records,
            # so a Redis outage should cost some over-use, not a full API outage.
            self._metrics.budget_fail_open.inc()
            log.warning("budget store unavailable, allowing request: %s", exc)
            return Reservation(allowed=True, fail_open=True)
        if not allowed:
            self._metrics.budget_rejected.labels(tenant.name).inc()
        return Reservation(allowed=bool(allowed), retry_after_s=retry_ms / 1000, remaining=float(remaining))

    async def refund(self, tenant: Tenant, amount: int) -> None:
        if amount <= 0:
            return
        try:
            await self._refund(keys=[self._key(tenant)], args=[tenant.tpm_limit, amount])
        except (RedisError, OSError) as exc:
            log.warning("budget refund failed: %s", exc)


def retry_after_header(seconds: float) -> str:
    return str(max(1, math.ceil(seconds)))
