# llm-inference-gateway

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

An OpenAI-compatible gateway that sits in front of LLM model replicas. It decides **who may send how much**
(per-tenant token budgets), **where each request goes** (least-loaded routing with admission control),
**what happens when a replica breaks** (retries before the first token, circuit breakers), and **what was
used** (per-request usage metering). It streams tokens through without buffering and measures time to first
token for every request.

**Stack:** Python 3.12 · FastAPI · httpx (async streaming) · Redis (Lua) · PostgreSQL (asyncpg, COPY) · Prometheus · Grafana · Docker · GitHub Actions

---

## Problem

Serving open models in production means many tenants sharing a small number of expensive GPU replicas. Most
of the hard problems sit in front of the model, not inside it:

- A burst from one tenant must not take capacity from everyone else, and the limit must hold across every gateway instance.
- Replicas saturate, restart and fail. Users should see as few of those failures as possible, and a replica that keeps failing should stop getting traffic.
- Users judge an LLM API by **time to first token (TTFT)**, so streaming has to pass through without buffering, and TTFT has to be measured.
- Every token has to be counted for billing without slowing the request path.

The model replicas here are a **mock** (`mockmodel/`) that reproduces the timing of a real one: prefill cost
grows with prompt length, decode slows as the batch fills, requests queue when batch slots run out, and
faults can be switched on. That makes the gateway fully testable and load-testable without GPUs.

## Architecture

```mermaid
flowchart LR
    c([Client<br/>OpenAI SDK / curl]) -->|POST /v1/chat/completions<br/>Bearer sk-...| auth[Auth<br/>key hash → tenant<br/>30s cache]
    auth --> budget{Token budget<br/>reserve prompt+max_tokens}
    budget -->|Lua token bucket| redis[(Redis)]
    budget -->|429 + Retry-After| c
    budget --> router[Replica pool<br/>power-of-two-choices<br/>in-flight cap + queue<br/>circuit breaker]
    router -->|SSE stream| ra[replica-a]
    router --> rb[replica-b]
    router -.retry before 1st token.-> rc[replica-c<br/>faulty]
    router -->|tokens streamed through| c
    router --> settle[Settle<br/>refund unused budget<br/>metrics]
    settle --> q[[bounded queue]] -->|COPY every 1s| pg[(Postgres<br/>usage_records)]
    gw[[/metrics]] --> prom[Prometheus] --> graf[Grafana]
```

Request path, in order:

1. **Auth.** `Authorization: Bearer sk-...` is hashed (SHA-256) and looked up. Keys are never stored in plain text.
2. **Budget.** Reserve `estimated_prompt_tokens + max_tokens` from the tenant's tokens-per-minute bucket in Redis. If it doesn't fit, return `429` with `Retry-After`.
3. **Route.** Pick a replica (least loaded of two random healthy ones). If all are at their in-flight limit, wait up to 2s for a slot, then return `503`.
4. **Stream.** Forward the request and relay SSE chunks as they arrive. If the replica fails **before the first chunk**, retry on a different replica.
5. **Settle** (after the stream ends, however it ends): release the replica, refund the unused part of the reservation, record metrics, and queue a usage row.

## Design decisions and trade-offs

| Decision | Why | Cost / what I'd change at scale |
|---|---|---|
| **Reserve the worst case (`prompt + max_tokens`) up front, refund after** | A budget check on "tokens used so far" lets 100 concurrent long requests all pass before any finish. Reserving up front makes the limit hold under bursts. | Long `max_tokens` values tie up budget until the request ends. Users who set `max_tokens` close to what they need get more throughput. |
| **Token bucket in a Redis Lua script, using Redis `TIME`** | Atomic across all gateway instances, and one network round trip. Redis's clock means instances with clock skew still agree. | Redis is one more dependency on the hot path, about 0.2 ms per request. |
| **Budget fails open when Redis is down** | The budget protects shared capacity. Billing comes from usage records, so a Redis outage should cost some over-use, not a full outage. Counted in `gateway_budget_fail_open_total`. | A free tier with abuse risk might choose to fail closed instead. |
| **Power-of-two-choices routing** | Nearly as good as picking the global least-loaded replica, without every gateway instance stampeding the same one. | Uses in-flight counts, not real GPU load. With replica-reported queue depth or KV-cache use, routing could be smarter (and prefix-aware for cache hits). |
| **Admission control: per-replica in-flight cap + bounded wait** | Keeps replicas within the batch size they were tuned for, so latency for admitted requests stays stable. Excess load gets a fast, honest `503` instead of an ever-growing TTFT. | The cap is per gateway process. With N gateway instances, a replica can see up to N × cap. A shared counter (Redis) or replica-side backpressure fixes that. |
| **Retry only before the first token** | Once a client has received tokens, restarting the answer on another replica would show it twice. So mid-stream failures are reported as an SSE error event, and the replica is marked failed. | A mid-stream failure costs the user that response. |
| **Circuit breaker per replica** (5 consecutive failures → open for 10s → one probe) | Stops sending traffic to a broken replica within a few requests, and finds out automatically when it recovers. | Counts consecutive failures, not a failure rate. A replica failing 30% of the time never trips it, and is handled by retries instead. |
| **Batching is the replica's job, not the gateway's** | Continuous batching happens per decode step inside the engine (vLLM, TensorRT-LLM, SGLang). A gateway can't batch streaming requests usefully. The gateway's job is keeping each replica's batch full but not overfull, which is what admission control does. | None worth noting. |
| **Non-streaming requests are streamed internally** | One code path, and TTFT is measured for every request. | The gateway assembles the full message in memory, which is fine for chat-sized responses. |
| **Usage rows go through a bounded queue, then `COPY` every second** | The request path never waits on Postgres. `COPY` writes thousands of rows per round trip. | Rows still queued are lost on a hard kill (a clean shutdown flushes them). For billing at scale, put a durable log (Kafka or Redis Streams) in between. |
| **API key cache with a 30s TTL** | Auth costs no database round trip on the hot path. | A revoked key keeps working for up to 30s on each instance. Pub/sub invalidation would fix that if it matters. |
| **Prompt tokens are estimated (~4 chars/token)** | The estimate only sizes the reservation. The replica's reported `usage` settles the real number. | A real deployment would use the model's tokenizer for a tighter reservation. |

## Failure modes

| What breaks | What the client sees | Where you see it |
|---|---|---|
| A replica returns 5xx or refuses connections | Nothing: the request is retried on another replica. After 5 in a row, that replica's circuit opens. | `gateway_upstream_retries_total`, `gateway_replica_breaker_open` |
| A replica dies mid-stream | The tokens so far, then an SSE `error` event and `[DONE]`. Non-streaming clients get `502`. | `gateway_requests_total{status="upstream_error"}`, usage row with `status=upstream_error` |
| Every replica is busy | `503` + `Retry-After` after waiting up to 2s | `gateway_queue_wait_seconds`, `{status="overloaded"}` |
| Every replica's circuit is open | Immediate `503` (no queueing) | `{status="no_healthy_replica"}` |
| Tenant over budget | `429` + `Retry-After`, computed from the bucket's refill rate | `gateway_budget_rejected_total{tenant}` |
| Redis down | Requests still served, but budgets aren't enforced | `gateway_budget_fail_open_total` |
| Postgres slow or down | Requests still served. Usage rows queue in memory up to 10k, then get dropped and counted. | `gateway_usage_dropped_total` |
| Client disconnects mid-stream | The upstream stream is closed, the replica slot is freed, and unused budget is refunded | usage row with `status=client_disconnected` |

## Performance

<!-- Filled from the CI "Load test (streaming)" job. Never estimated. -->

Setup: one GitHub-hosted runner runs everything in Docker Compose: the load generator, the gateway
(limited to 1 CPU / 512 MB), three mock replicas, Postgres and Redis. 32 concurrent streaming clients,
60 s, `max_tokens=64`. `replica-c` is faulty on purpose: 10% of its requests return 500 before the first
token, and 2% break mid-stream.

| | run 1 (`7afb0a4`) | run 2 (`840100a`) |
|---|---|---|
| requests / rps | 3,418 / 56.5 | 3,831 / 63.3 |
| output tokens/s | 2,655 | 2,983 |
| error rate (all mid-stream) | 0.73% | 0.68% |
| client TTFT p50 / p95 / p99 | 50.9 / 309.6 / 409.5 ms | 20.6 / 50.6 / 108.4 ms |
| client total p50 / p95 | 564.8 / 779.7 ms | 506.3 / 655.2 ms |
| retries before first token | 120 | 164 |
| circuit breakers open at end | 0 | 0 |

How to read these numbers:

- **Every error is a mid-stream break on the faulty replica.** All 500s happened before the first token,
  so the gateway retried them on another replica, and the client never saw them. A stream that already
  sent tokens is not retried, because the client already has part of the answer. The gateway closes
  it with an SSE error event.
- **The same code gave a 6× different TTFT p95 between runs.** Run 2 also exported the gateway's own
  histograms. Every replica acquisition waited under 1 ms (3,995 acquisitions = 3,831 requests + 164
  retries). 94% of the gateway-measured TTFTs were ≤ 25 ms, and all were ≤ 100 ms. So the run-1 tail
  was not gateway queueing. The likely cause is CPU contention on the shared runner, which runs the load generator
  and six containers. Run 1 did not export these histograms, so it does not prove this.
- The CI gate is TTFT p95 < 500 ms and error rate < 1%. It catches real regressions, and a noisy runner
  does not make it fail.
- In both runs, no usage row was dropped and the budget never failed open. In run 1, 3,398 usage rows
  were written to Postgres, with 160,297 completion tokens.

These numbers come from a mock model. They measure the gateway's overhead and failure handling, not
inference speed.

## Run it

```bash
docker compose up -d --build        # gateway :8000, 3 mock replicas, Postgres, Redis, Prometheus :9090, Grafana :3000
KEY=$(docker compose exec -T gateway python -m gateway.cli create-tenant --name demo --tpm 200000)

curl -N localhost:8000/v1/chat/completions -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"demo-8b","stream":true,"max_tokens":32,"messages":[{"role":"user","content":"hi"}]}'
```

It works with the OpenAI SDK, too:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key=KEY)
for chunk in client.chat.completions.create(
    model="demo-8b", stream=True, messages=[{"role": "user", "content": "hi"}]
):
    print(chunk.choices[0].delta.content or "", end="")
```

Grafana (http://localhost:3000, no login) has an **LLM gateway** dashboard: requests by outcome, TTFT
p50/p95/p99, tokens/s, in-flight per replica, open circuits, retries and queue wait, and budget rejections.

```bash
pip install -e ".[dev]" && pytest          # unit + API tests; the Postgres tests need Docker
python loadtest/bench.py --key $KEY --concurrency 32 --duration 60
```

## Project layout

```
gateway/
  main.py        app factory, routes, auth dependency, lifespan wiring
  service.py     request path: budget → route → stream → settle
  router.py      replica pool: power-of-two-choices, admission control, circuit breaker
  budget.py      Redis Lua token bucket: reserve / refund
  auth.py        API key hashing, tenant lookup with TTL cache
  usage.py       bounded queue + COPY writer for usage rows
  db.py          asyncpg pool, SQL migrations under an advisory lock
  cli.py         create-tenant
mockmodel/       timing-realistic stand-in for a GPU replica (OpenAI SSE format)
loadtest/        streaming benchmark that measures TTFT (k6 can't read a stream as it arrives)
tests/           router and budget unit tests, API tests with in-process replicas, Postgres tests
```

## License

MIT
