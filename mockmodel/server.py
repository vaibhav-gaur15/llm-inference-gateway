"""A stand-in for one GPU model replica, so the gateway can be built, tested and load-tested without GPUs.

It is not a model. It reproduces the timing shape that matters to the layer in front of it:

* prefill: time before the first token grows with prompt length;
* decode: tokens stream one by one, and each token gets slower as more requests share the batch;
* batch slots: past ``max_batch`` concurrent requests, new ones wait for a slot, so time-to-first-token rises
  under load exactly when a real replica saturates;
* faults: a share of requests can fail before the first byte (HTTP 500) or die mid-stream.

It speaks the OpenAI streaming format (``text/event-stream`` chunks, a final usage chunk, ``data: [DONE]``).
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
import uuid
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

WORDS = (
    "the quick model streams tokens while the gateway routes requests across replicas and keeps "
    "latency low under load with budgets breakers and queues"
).split()


@dataclass(frozen=True)
class MockConfig:
    name: str = "replica"
    prefill_ms_per_1k_tokens: float = 40.0
    decode_ms_per_token: float = 8.0
    batch_slowdown: float = 0.03  # each extra request in the batch makes decode 3% slower
    max_batch: int = 16
    failure_rate: float = 0.0  # fail with HTTP 500 before streaming
    midstream_failure_rate: float = 0.0  # die after a few tokens
    seed: int | None = None

    @classmethod
    def from_env(cls) -> MockConfig:
        def f(name: str, default: float) -> float:
            return float(os.environ.get(name, default))

        return cls(
            name=os.environ.get("MOCK_NAME", "replica"),
            prefill_ms_per_1k_tokens=f("MOCK_PREFILL_MS_PER_1K", 40.0),
            decode_ms_per_token=f("MOCK_DECODE_MS_PER_TOKEN", 8.0),
            batch_slowdown=f("MOCK_BATCH_SLOWDOWN", 0.03),
            max_batch=int(f("MOCK_MAX_BATCH", 16)),
            failure_rate=f("MOCK_FAILURE_RATE", 0.0),
            midstream_failure_rate=f("MOCK_MIDSTREAM_FAILURE_RATE", 0.0),
        )


def estimate_prompt_tokens(messages: list[dict]) -> int:
    # Roughly 4 characters per token for English text, plus a few tokens of chat framing per message.
    return sum(len(str(m.get("content", ""))) // 4 + 4 for m in messages)


class MidStreamFailure(RuntimeError):
    pass


def create_mock_app(config: MockConfig | None = None) -> FastAPI:
    cfg = config or MockConfig.from_env()
    rng = random.Random(cfg.seed)
    slots = asyncio.Semaphore(cfg.max_batch)
    state = {"active": 0}

    app = FastAPI(title=f"mock model ({cfg.name})")

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "replica": cfg.name, "active": state["active"]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        if rng.random() < cfg.failure_rate:
            return JSONResponse({"error": {"message": "injected failure"}}, status_code=500)

        model = body.get("model", "mock")
        prompt_tokens = estimate_prompt_tokens(body.get("messages", []))
        max_tokens = int(body.get("max_tokens") or 64)
        # Real answers rarely use the whole max_tokens; that gap is what the gateway refunds to the budget.
        n_tokens = max(1, int(max_tokens * rng.uniform(0.5, 1.0)))
        fail_mid = rng.random() < cfg.midstream_failure_rate
        die_after = rng.randint(1, max(1, n_tokens - 1)) if fail_mid else None
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        def chunk(delta: dict, finish: str | None = None, usage: dict | None = None) -> bytes:
            payload: dict = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [] if usage else [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            if usage:
                payload["usage"] = usage
            return f"data: {json.dumps(payload)}\n\n".encode()

        async def generate():
            async with slots:  # wait for a batch slot: this is where queueing shows up as higher TTFT
                state["active"] += 1
                try:
                    await asyncio.sleep(cfg.prefill_ms_per_1k_tokens * prompt_tokens / 1000 / 1000)
                    yield chunk({"role": "assistant", "content": ""})
                    for i in range(n_tokens):
                        if die_after is not None and i == die_after:
                            raise MidStreamFailure("injected mid-stream failure")
                        slowdown = 1 + cfg.batch_slowdown * (state["active"] - 1)
                        await asyncio.sleep(cfg.decode_ms_per_token * slowdown / 1000)
                        word = WORDS[i % len(WORDS)]
                        yield chunk({"content": word if i == 0 else " " + word})
                    yield chunk({}, finish="stop" if n_tokens < max_tokens else "length")
                    yield chunk(
                        {},
                        usage={
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": n_tokens,
                            "total_tokens": prompt_tokens + n_tokens,
                        },
                    )
                    yield b"data: [DONE]\n\n"
                finally:
                    state["active"] -= 1

        return StreamingResponse(generate(), media_type="text/event-stream")

    return app
