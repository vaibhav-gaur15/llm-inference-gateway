"""End-to-end through the HTTP API, with in-process replicas (the mock model app, or stubs that fail in
specific ways), fake Redis and in-memory tenant/usage stores."""

import json

import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient

from gateway.auth import InMemoryTenantStore, Tenant
from gateway.config import Settings
from gateway.main import create_app
from gateway.usage import InMemoryUsageSink
from mockmodel.server import MockConfig, create_mock_app

KEY = "sk-test"
TENANT = Tenant(id=1, name="acme", tpm_limit=100_000)
AUTH = {"Authorization": f"Bearer {KEY}"}


class Routing(httpx.AsyncBaseTransport):
    """Sends each replica URL to its own in-process transport."""

    def __init__(self, routes: dict[str, httpx.AsyncBaseTransport]) -> None:
        self.routes = routes

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self.routes[request.url.host].handle_async_request(request)


def fast_mock(**kw) -> httpx.ASGITransport:
    cfg = MockConfig(prefill_ms_per_1k_tokens=0, decode_ms_per_token=0, seed=7, **kw)
    return httpx.ASGITransport(app=create_mock_app(cfg))


def always_500() -> httpx.MockTransport:
    return httpx.MockTransport(lambda req: httpx.Response(500, json={"error": "boom"}))


class _BreaksAfter(httpx.AsyncByteStream):
    def __init__(self, n_chunks: int) -> None:
        self.n = n_chunks

    async def __aiter__(self):
        for i in range(self.n):
            delta = {"content": f"tok{i} "}
            yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': delta}]})}\n\n".encode()
        raise httpx.ReadError("replica died")


def breaks_midstream(n_chunks=3) -> httpx.MockTransport:
    return httpx.MockTransport(lambda req: httpx.Response(200, stream=_BreaksAfter(n_chunks)))


def build(routes: dict, *, tenant=TENANT, redis_factory=None, **settings_kw):
    settings = Settings(replicas={"demo-8b": [f"http://{h}" for h in routes]}, **settings_kw)
    tenants = InMemoryTenantStore()
    tenants.add(tenant, KEY)
    sink = InMemoryUsageSink()
    server = fakeredis.FakeServer()
    app = create_app(
        settings,
        tenant_store=tenants,
        usage_sink=sink,
        redis_factory=redis_factory or (lambda: fakeredis.aioredis.FakeRedis(server=server)),
        http_factory=lambda: httpx.AsyncClient(transport=Routing(routes)),
    )
    return app, sink


def chat(client, stream=False, max_tokens=20, model="demo-8b", headers=AUTH):
    body = {"model": model, "messages": [{"role": "user", "content": "hello there"}], "stream": stream}
    body["max_tokens"] = max_tokens
    return client.post("/v1/chat/completions", json=body, headers=headers)


def sse_events(text: str) -> list:
    out = []
    for line in text.splitlines():
        if line.startswith("data:"):
            data = line[5:].strip()
            out.append(data if data == "[DONE]" else json.loads(data))
    return out


def drain(client):
    client.portal.call(client.app.state.gateway.drain)


def test_streaming_relays_tokens_and_records_usage():
    app, sink = build({"a": fast_mock()})
    with TestClient(app) as client:
        r = chat(client, stream=True)
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        events = sse_events(r.text)
        assert events[-1] == "[DONE]"
        content = "".join(
            c["delta"].get("content", "") for e in events if isinstance(e, dict) for c in e.get("choices", [])
        )
        assert content.strip()
        drain(client)
    (rec,) = sink.records
    assert rec.status == "ok" and rec.tenant_id == TENANT.id
    assert 10 <= rec.completion_tokens <= 20  # from the replica's usage chunk
    assert rec.ttft_ms is not None


def test_non_streaming_returns_one_message():
    app, _ = build({"a": fast_mock()})
    with TestClient(app) as client:
        r = chat(client, stream=False)
        assert r.status_code == 200
        body = r.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["content"]
        assert body["usage"]["completion_tokens"] > 0


@pytest.mark.parametrize(
    "headers,status",
    [({}, 401), ({"Authorization": "Bearer sk-wrong"}, 401), ({"Authorization": "Basic abc"}, 401)],
)
def test_requires_a_valid_api_key(headers, status):
    app, _ = build({"a": fast_mock()})
    with TestClient(app) as client:
        r = chat(client, headers=headers)
        assert r.status_code == status
        assert r.json()["error"]["type"] == "authentication_error"


def test_unknown_model_is_404():
    app, _ = build({"a": fast_mock()})
    with TestClient(app) as client:
        assert chat(client, model="nope").status_code == 404


def test_request_larger_than_the_whole_budget_is_400():
    app, _ = build({"a": fast_mock()}, tenant=Tenant(1, "tiny", tpm_limit=100))
    with TestClient(app) as client:
        assert chat(client, max_tokens=500).status_code == 400


def test_exhausted_budget_is_429_with_retry_after():
    tenant = Tenant(1, "small", tpm_limit=1000)
    app, _ = build({"a": fast_mock()}, tenant=tenant)
    with TestClient(app) as client:
        client.portal.call(client.app.state.gateway.budget.reserve, tenant, 990)
        r = chat(client, max_tokens=100)
        assert r.status_code == 429
        assert int(r.headers["Retry-After"]) >= 1


def test_unused_max_tokens_are_refunded():
    tenant = Tenant(1, "small", tpm_limit=1000)
    app, sink = build({"a": fast_mock()}, tenant=tenant)
    with TestClient(app) as client:
        # Each request reserves ~600 but uses 300-600. Without refunds the second one would be rejected.
        assert chat(client, max_tokens=600).status_code == 200
        drain(client)
        budget = client.app.state.gateway.budget
        remaining = client.portal.call(budget.reserve, tenant, 1).remaining
        used = sink.records[0].prompt_tokens + sink.records[0].completion_tokens
        assert remaining == pytest.approx(1000 - used - 1, abs=5)  # small refill since the request


def test_failing_replica_is_retried_on_another_and_then_circuit_opens():
    app, sink = build({"bad": always_500(), "good": fast_mock()}, breaker_failure_threshold=2)
    with TestClient(app) as client:
        for _ in range(10):
            assert chat(client).status_code == 200  # the client never sees the bad replica's 500s
        drain(client)
        metrics = client.get("/metrics").text
    assert 'gateway_upstream_retries_total{model="demo-8b"}' in metrics
    assert 'gateway_replica_breaker_open{model="demo-8b",replica="http://bad"} 1.0' in metrics
    assert all(r.status == "ok" for r in sink.records)


def test_all_replicas_failing_is_502_and_budget_refunded():
    tenant = Tenant(1, "small", tpm_limit=1000)
    app, sink = build({"x": always_500(), "y": always_500()}, tenant=tenant)
    with TestClient(app) as client:
        r = chat(client, max_tokens=500)
        assert r.status_code == 502
        drain(client)
        assert client.portal.call(client.app.state.gateway.budget.reserve, tenant, 900).allowed
    assert sink.records == []  # nothing was served, nothing is billed


def test_midstream_failure_is_reported_in_stream_not_retried():
    app, sink = build({"a": breaks_midstream(3)})
    with TestClient(app) as client:
        r = chat(client, stream=True)
        assert r.status_code == 200  # headers were already sent when the replica died
        events = sse_events(r.text)
        assert events[-2]["error"]["type"] == "upstream_error"
        assert events[-1] == "[DONE]"
        drain(client)
    (rec,) = sink.records
    assert rec.status == "upstream_error"
    assert rec.completion_tokens == 3  # counted from chunks, since no usage chunk arrived


def test_midstream_failure_non_streaming_is_502():
    app, _ = build({"a": breaks_midstream(2)})
    with TestClient(app) as client:
        assert chat(client, stream=False).status_code == 502


def test_serves_requests_when_redis_is_down():
    from redis.asyncio import Redis

    app, _ = build(
        {"a": fast_mock()},
        redis_factory=lambda: Redis(host="127.0.0.1", port=1, socket_connect_timeout=0.1),
    )
    with TestClient(app) as client:
        assert chat(client).status_code == 200
        assert "gateway_budget_fail_open_total 1.0" in client.get("/metrics").text


def test_models_and_health():
    app, _ = build({"a": fast_mock()})
    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/v1/models", headers=AUTH).json()["data"][0]["id"] == "demo-8b"
