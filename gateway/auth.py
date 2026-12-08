from __future__ import annotations

import hashlib
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import asyncpg


@dataclass(frozen=True)
class Tenant:
    id: int
    name: str
    tpm_limit: int  # tokens per minute (prompt + completion)


def hash_key(api_key: str) -> str:
    # Keys are stored only as SHA-256. Lookup is by hash, so there is no string comparison to time.
    # A fast hash is fine here because keys are 32 random bytes, not guessable passwords.
    return hashlib.sha256(api_key.encode()).hexdigest()


def new_api_key() -> str:
    return "sk-" + secrets.token_urlsafe(32)


class TenantStore(Protocol):
    async def by_key(self, api_key: str) -> Tenant | None: ...


class InMemoryTenantStore:
    def __init__(self) -> None:
        self._by_hash: dict[str, Tenant] = {}

    def add(self, tenant: Tenant, api_key: str) -> None:
        self._by_hash[hash_key(api_key)] = tenant

    async def by_key(self, api_key: str) -> Tenant | None:
        return self._by_hash.get(hash_key(api_key))


class PostgresTenantStore:
    """Key lookups hit Postgres once per TTL, then come from memory.

    Trade-off: a revoked key keeps working for up to ``ttl_s`` on each gateway instance. Unknown keys are
    cached for a shorter time so a key created a moment ago works quickly.
    """

    _MAX_ENTRIES = 10_000

    def __init__(self, pool: asyncpg.Pool, ttl_s: float = 30.0, clock: Callable[[], float] = time.monotonic):
        self._pool = pool
        self._ttl = ttl_s
        self._clock = clock
        self._cache: dict[str, tuple[float, Tenant | None]] = {}

    async def by_key(self, api_key: str) -> Tenant | None:
        h = hash_key(api_key)
        now = self._clock()
        hit = self._cache.get(h)
        if hit and hit[0] > now:
            return hit[1]
        row = await self._pool.fetchrow(
            "SELECT id, name, tpm_limit FROM tenants WHERE api_key_hash = $1 AND active", h
        )
        tenant = Tenant(row["id"], row["name"], row["tpm_limit"]) if row else None
        if len(self._cache) >= self._MAX_ENTRIES:
            self._cache.clear()  # crude bound; a key scan can't grow memory without limit
        self._cache[h] = (now + (self._ttl if tenant else min(self._ttl, 5.0)), tenant)
        return tenant
