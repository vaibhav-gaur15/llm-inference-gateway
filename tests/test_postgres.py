"""Against a real Postgres in a container. Skipped when Docker is not available (CI always has it)."""

from datetime import UTC, datetime

import pytest

from gateway import db
from gateway.auth import PostgresTenantStore, hash_key
from gateway.metrics import Metrics
from gateway.usage import PostgresUsageWriter, UsageRecord


def _docker_available() -> bool:
    try:
        import docker

        docker.from_env().ping()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _docker_available(), reason="Docker is not available")


@pytest.fixture(scope="module")
def dsn():
    from testcontainers.postgres import PostgresContainer

    with PostgresContainer("postgres:17-alpine", driver=None) as pg:
        yield pg.get_connection_url()


@pytest.fixture
async def pool(dsn):
    p = await db.connect(dsn)
    await db.migrate(p)
    await p.execute("TRUNCATE usage_records, tenants RESTART IDENTITY")
    yield p
    await p.close()


async def test_migrations_apply_once(pool):
    assert await db.migrate(pool) == []  # second run is a no-op
    versions = [r["version"] for r in await pool.fetch("SELECT version FROM schema_migrations")]
    assert versions == ["001_init.sql"]


async def test_tenant_lookup_is_by_hash_and_cached(pool):
    await pool.execute(
        "INSERT INTO tenants (name, api_key_hash, tpm_limit) VALUES ('acme', $1, 5000)", hash_key("sk-a")
    )
    store = PostgresTenantStore(pool, ttl_s=60)
    tenant = await store.by_key("sk-a")
    assert tenant.name == "acme" and tenant.tpm_limit == 5000
    assert await store.by_key("sk-unknown") is None

    await pool.execute("UPDATE tenants SET active = false")
    assert await store.by_key("sk-a") == tenant  # still cached: revocation waits for the TTL
    assert await PostgresTenantStore(pool).by_key("sk-a") is None  # a fresh cache sees it


async def test_usage_writer_copies_batches(pool):
    tid = await pool.fetchval(
        "INSERT INTO tenants (name, api_key_hash, tpm_limit) VALUES ('t', $1, 1) RETURNING id",
        hash_key("sk-t"),
    )
    writer = PostgresUsageWriter(pool, Metrics(), flush_interval_s=60)
    now = datetime.now(UTC)
    for i in range(250):
        writer.record(UsageRecord(tid, "demo-8b", 10, i, "ok", 100, 20, now))
    await writer.stop()  # flushes what is queued
    row = await pool.fetchrow("SELECT count(*) AS n, sum(completion_tokens) AS c FROM usage_records")
    assert row["n"] == 250 and row["c"] == sum(range(250))
