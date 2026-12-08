# No `from __future__ import annotations` here: FastAPI resolves route signatures at runtime, and the
# dependency alias below is local to create_app, so string annotations could not be resolved.
import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Header, Request
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.asyncio import Redis

from gateway import db
from gateway.auth import PostgresTenantStore, Tenant, TenantStore
from gateway.budget import TokenBudget
from gateway.config import Settings
from gateway.errors import ApiError, api_error_handler
from gateway.metrics import Metrics
from gateway.router import ReplicaPool
from gateway.schemas import ChatRequest
from gateway.service import Gateway
from gateway.usage import PostgresUsageWriter, UsageSink

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per upstream call is noise; metrics cover it


def create_app(
    settings: Settings | None = None,
    *,
    tenant_store: TenantStore | None = None,
    usage_sink: UsageSink | None = None,
    redis_factory: Callable[[], Redis] | None = None,
    http_factory: Callable[[], httpx.AsyncClient] | None = None,
) -> FastAPI:
    """Build the app. Every external dependency can be swapped, which is how the tests run without
    Postgres, Redis or model servers. With no overrides it wires the real ones from ``settings``."""
    settings = settings or Settings()
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pg_pool = None
        if tenant_store is None or usage_sink is None:
            pg_pool = await db.connect(settings.database_url)
            await db.migrate(pg_pool)
        tenants = tenant_store or PostgresTenantStore(pg_pool, ttl_s=settings.tenant_cache_ttl_s)
        usage = usage_sink or PostgresUsageWriter(
            pg_pool, metrics, settings.usage_flush_interval_s, settings.usage_queue_max
        )
        redis = (
            redis_factory
            or (lambda: Redis.from_url(settings.redis_url, socket_timeout=0.25, socket_connect_timeout=0.25))
        )()
        total_slots = settings.replica_max_inflight * sum(len(u) for u in settings.replicas.values())
        http = (
            http_factory
            or (
                lambda: httpx.AsyncClient(
                    timeout=httpx.Timeout(
                        connect=settings.upstream_connect_timeout_s,
                        read=settings.upstream_read_timeout_s,
                        write=5.0,
                        pool=settings.queue_timeout_s,
                    ),
                    limits=httpx.Limits(max_connections=total_slots, max_keepalive_connections=total_slots),
                )
            )
        )()
        pools = {
            model: ReplicaPool(
                model,
                urls,
                max_inflight=settings.replica_max_inflight,
                failure_threshold=settings.breaker_failure_threshold,
                cooldown_s=settings.breaker_cooldown_s,
                metrics=metrics,
            )
            for model, urls in settings.replicas.items()
        }
        await usage.start()
        app.state.tenants = tenants
        app.state.gateway = Gateway(settings, pools, TokenBudget(redis, metrics), usage, http, metrics)
        try:
            yield
        finally:
            await app.state.gateway.drain()
            await usage.stop()
            await http.aclose()
            await redis.aclose()
            if pg_pool is not None:
                await pg_pool.close()

    app = FastAPI(title="LLM inference gateway", lifespan=lifespan)
    app.add_exception_handler(ApiError, api_error_handler)

    async def current_tenant(
        request: Request, authorization: Annotated[str | None, Header()] = None
    ) -> Tenant:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise ApiError(401, "missing API key (Authorization: Bearer sk-...)", "authentication_error")
        tenant = await request.app.state.tenants.by_key(authorization[7:].strip())
        if tenant is None:
            raise ApiError(401, "invalid API key", "authentication_error")
        return tenant

    AuthedTenant = Annotated[Tenant, Depends(current_tenant)]

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatRequest, request: Request, tenant: AuthedTenant):
        return await request.app.state.gateway.chat(tenant, req)

    @app.get("/v1/models")
    async def list_models(_: AuthedTenant):
        return {"object": "list", "data": [{"id": m, "object": "model"} for m in settings.replicas]}

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/metrics")
    async def prometheus_metrics():
        return PlainTextResponse(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    app.state.metrics = metrics
    return app
