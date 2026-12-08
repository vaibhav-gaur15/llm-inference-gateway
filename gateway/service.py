"""The request path: budget -> pick replica -> stream -> settle (refund, metrics, usage)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx
from fastapi.responses import JSONResponse, StreamingResponse

from gateway.auth import Tenant
from gateway.budget import TokenBudget, retry_after_header
from gateway.config import Settings
from gateway.errors import ApiError
from gateway.metrics import Metrics
from gateway.router import NoCapacity, NoHealthyReplica, Replica, ReplicaPool
from gateway.schemas import ChatRequest, estimate_prompt_tokens
from gateway.usage import UsageRecord, UsageSink

log = logging.getLogger(__name__)


class UpstreamUnavailable(Exception):
    pass


@dataclass
class Upstream:
    replica: Replica
    response: httpx.Response
    lines: AsyncIterator[str]
    first_line: str


@dataclass
class Settlement:
    """Everything known about a request once its stream ends, however it ends."""

    status: str = "ok"
    replica_ok: bool = True
    prompt_tokens: int | None = None
    completion_tokens: int = 0
    ttft_s: float | None = None


def _sse(payload: dict | str) -> bytes:
    data = payload if isinstance(payload, str) else json.dumps(payload)
    return f"data: {data}\n\n".encode()


async def _next_data_line(lines: AsyncIterator[str]) -> str | None:
    async for line in lines:
        if line.strip():
            return line
    return None


class Gateway:
    def __init__(
        self,
        settings: Settings,
        pools: dict[str, ReplicaPool],
        budget: TokenBudget,
        usage: UsageSink,
        http: httpx.AsyncClient,
        metrics: Metrics,
    ) -> None:
        self.settings = settings
        self.pools = pools
        self.budget = budget
        self.usage = usage
        self.http = http
        self.metrics = metrics
        self._background: set[asyncio.Task] = set()

    # -- entry point -------------------------------------------------------------------------------------

    async def chat(self, tenant: Tenant, req: ChatRequest):
        pool = self.pools.get(req.model)
        if pool is None:
            raise ApiError(404, f"model '{req.model}' is not served here", "model_not_found")

        max_tokens = req.max_tokens or self.settings.default_max_tokens
        est_prompt = estimate_prompt_tokens(req.messages)
        reserved = est_prompt + max_tokens
        if reserved > tenant.tpm_limit:
            raise ApiError(
                400,
                f"request needs up to {reserved} tokens, above your limit of {tenant.tpm_limit} per minute; "
                "lower max_tokens or shorten the prompt",
                "invalid_request_error",
            )

        reservation = await self.budget.reserve(tenant, reserved)
        if not reservation.allowed:
            self.metrics.requests.labels(req.model, "rate_limited").inc()
            raise ApiError(
                429,
                "token budget exhausted, retry later",
                "rate_limit_exceeded",
                headers={"Retry-After": retry_after_header(reservation.retry_after_s)},
            )

        started = time.perf_counter()
        body = req.model_dump(exclude_none=True)
        body.update(stream=True, max_tokens=max_tokens, stream_options={"include_usage": True})

        try:
            upstream = await self._open_upstream(pool, body)
        except (NoCapacity, NoHealthyReplica, UpstreamUnavailable) as exc:
            self._spawn(self.budget.refund(tenant, reserved))
            status, code, message = {
                NoCapacity: ("overloaded", 503, "all replicas are busy, retry shortly"),
                NoHealthyReplica: ("no_healthy_replica", 503, "no healthy replica for this model"),
                UpstreamUnavailable: ("upstream_error", 502, "model replicas failed to respond"),
            }[type(exc)]
            self.metrics.requests.labels(req.model, status).inc()
            raise ApiError(code, message, status, headers={"Retry-After": "1"}) from exc

        stream = self._relay(upstream, pool, tenant, req.model, reserved, est_prompt, started)
        if req.stream:
            return StreamingResponse(stream, media_type="text/event-stream")
        return await self._collect(stream, req.model)

    # -- upstream ----------------------------------------------------------------------------------------

    async def _open_upstream(self, pool: ReplicaPool, body: dict) -> Upstream:
        """Try replicas until one sends its first line.

        Retrying is safe only before the client has received anything. After the first token is relayed,
        a retry would make the client see the answer restart, so mid-stream failures are reported instead.
        """
        tried: set[str] = set()
        last_error: Exception | None = None
        for attempt in range(self.settings.max_attempts):
            wait_started = time.perf_counter()
            try:
                replica = await pool.acquire(self.settings.queue_timeout_s, frozenset(tried))
            except NoHealthyReplica:
                if attempt == 0:
                    raise
                break  # the replicas left were already tried
            self.metrics.queue_wait.labels(pool.model).observe(time.perf_counter() - wait_started)
            if attempt > 0:
                self.metrics.retries.labels(pool.model).inc()
            tried.add(replica.url)

            try:
                request = self.http.build_request("POST", f"{replica.url}/v1/chat/completions", json=body)
                response = await self.http.send(request, stream=True)
            except httpx.HTTPError as exc:
                await pool.release(replica, ok=False)
                last_error = exc
                continue

            if response.status_code >= 500:
                await response.aclose()
                await pool.release(replica, ok=False)
                last_error = UpstreamUnavailable(f"{replica.url} answered {response.status_code}")
                continue
            if response.status_code >= 400:
                # The request itself is bad; another replica would say the same. Not the replica's fault.
                detail = (await response.aread()).decode(errors="replace")[:500]
                await response.aclose()
                await pool.release(replica, ok=True)
                raise ApiError(response.status_code, detail or "rejected by model", "invalid_request_error")

            lines = response.aiter_lines()
            try:
                first = await _next_data_line(lines)
            except httpx.HTTPError as exc:
                first, last_error = None, exc
            if first is None:
                await response.aclose()
                await pool.release(replica, ok=False)
                last_error = last_error or UpstreamUnavailable("empty stream")
                continue
            return Upstream(replica, response, lines, first)

        raise UpstreamUnavailable(str(last_error))

    async def _relay(
        self,
        up: Upstream,
        pool: ReplicaPool,
        tenant: Tenant,
        model: str,
        reserved: int,
        est_prompt: int,
        started: float,
    ) -> AsyncIterator[bytes]:
        s = Settlement()
        counted_tokens = 0
        try:
            line: str | None = up.first_line
            while line is not None:
                if line.startswith("data:"):
                    data = line[5:].strip()
                    if data != "[DONE]":
                        chunk = json.loads(data)
                        if usage := chunk.get("usage"):
                            s.prompt_tokens = usage.get("prompt_tokens")
                            s.completion_tokens = usage.get("completion_tokens", 0)
                        for choice in chunk.get("choices") or []:
                            if (choice.get("delta") or {}).get("content"):
                                counted_tokens += 1
                                if s.ttft_s is None:
                                    s.ttft_s = time.perf_counter() - started
                    yield (line + "\n\n").encode()
                line = await _next_data_line(up.lines)
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            s.status, s.replica_ok = "upstream_error", False
            log.warning("replica %s failed mid-stream: %s", up.replica.url, exc)
            yield _sse({"error": {"message": "model replica failed mid-stream", "type": "upstream_error"}})
            yield _sse("[DONE]")
        except (asyncio.CancelledError, GeneratorExit):
            s.status = "client_disconnected"  # not the replica's fault
            raise
        finally:
            if not s.completion_tokens:
                s.completion_tokens = counted_tokens  # replica died before reporting usage
            # Cleanup awaits network calls, which is unsafe inside a generator being closed by a
            # disconnecting client, so it runs as its own task.
            self._spawn(self._settle(up, pool, tenant, model, reserved, est_prompt, started, s))

    async def _settle(
        self,
        up: Upstream,
        pool: ReplicaPool,
        tenant: Tenant,
        model: str,
        reserved: int,
        est_prompt: int,
        started: float,
        s: Settlement,
    ) -> None:
        try:
            await up.response.aclose()
        finally:
            await pool.release(up.replica, ok=s.replica_ok)
        prompt = s.prompt_tokens if s.prompt_tokens is not None else est_prompt
        used = prompt + s.completion_tokens
        await self.budget.refund(tenant, reserved - used)

        elapsed = time.perf_counter() - started
        self.metrics.requests.labels(model, s.status).inc()
        self.metrics.latency.labels(model).observe(elapsed)
        if s.ttft_s is not None:
            self.metrics.ttft.labels(model).observe(s.ttft_s)
        self.metrics.tokens.labels(model, "prompt").inc(prompt)
        self.metrics.tokens.labels(model, "completion").inc(s.completion_tokens)
        self.usage.record(
            UsageRecord(
                tenant_id=tenant.id,
                model=model,
                prompt_tokens=prompt,
                completion_tokens=s.completion_tokens,
                status=s.status,
                latency_ms=int(elapsed * 1000),
                ttft_ms=int(s.ttft_s * 1000) if s.ttft_s is not None else None,
                created_at=datetime.now(UTC),
            )
        )

    async def _collect(self, stream: AsyncIterator[bytes], model: str) -> JSONResponse:
        """Non-streaming clients: the gateway still streams from the replica (one code path, and TTFT is
        still measured) and assembles the final message."""
        parts: list[str] = []
        finish_reason, usage, error = None, None, None
        async for raw in stream:
            for line in raw.decode().splitlines():
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                chunk = json.loads(line[5:])
                if "error" in chunk:
                    error = chunk["error"]
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices") or []:
                    parts.append((choice.get("delta") or {}).get("content") or "")
                    finish_reason = choice.get("finish_reason") or finish_reason
        if error:
            return JSONResponse({"error": error}, status_code=502)
        return JSONResponse(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "".join(parts)},
                        "finish_reason": finish_reason or "stop",
                    }
                ],
                "usage": usage,
            }
        )

    # -- background work ---------------------------------------------------------------------------------

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        task.add_done_callback(_log_failure)

    async def drain(self) -> None:
        """Wait for in-flight settle/refund tasks (used at shutdown and in tests)."""
        while self._background:
            await asyncio.gather(*list(self._background), return_exceptions=True)


def _log_failure(task: asyncio.Task) -> None:
    if not task.cancelled() and task.exception():
        log.error("background task failed", exc_info=task.exception())
