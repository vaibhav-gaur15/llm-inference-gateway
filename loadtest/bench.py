"""Streaming load test for the gateway.

Why not k6: for an LLM API the number that matters most is time to first token (TTFT), which needs the
client to read the stream as it arrives. This script does that with asyncio + httpx.

Closed model: ``--concurrency`` clients each send one request after another for ``--duration`` seconds.

    python loadtest/bench.py --key sk-... --concurrency 32 --duration 60 --out results.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time

import httpx

PROMPTS = [
    "Summarise the trade-offs of continuous batching for LLM serving.",
    "Explain what time to first token measures and why users notice it.",
    "Write a short note on circuit breakers in distributed systems. " * 4,
    "List three ways to reduce GPU cost for inference workloads. " * 8,
]


def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]


async def one(client: httpx.AsyncClient, args, results: list[dict]) -> None:
    body = {
        "model": args.model,
        "stream": True,
        "max_tokens": args.max_tokens,
        "messages": [{"role": "user", "content": random.choice(PROMPTS)}],
    }
    t0 = time.perf_counter()
    rec = {"ok": False, "status": None, "ttft": None, "tokens": 0}
    try:
        async with client.stream("POST", "/v1/chat/completions", json=body) as r:
            rec["status"] = r.status_code
            if r.status_code != 200:
                await r.aread()
            else:
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if "error" in chunk:
                        rec["status"] = "midstream_error"
                        break
                    for ch in chunk.get("choices") or []:
                        if (ch.get("delta") or {}).get("content"):
                            if rec["ttft"] is None:
                                rec["ttft"] = time.perf_counter() - t0
                            rec["tokens"] += 1
                rec["ok"] = rec["status"] == 200
    except httpx.HTTPError as exc:
        rec["status"] = type(exc).__name__
    rec["total"] = time.perf_counter() - t0
    results.append(rec)


async def run(args) -> dict:
    results: list[dict] = []
    limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(
        base_url=args.url,
        headers={"Authorization": f"Bearer {args.key}"},
        timeout=httpx.Timeout(60.0),
        limits=limits,
    ) as client:
        end = time.perf_counter() + args.duration

        async def worker():
            while time.perf_counter() < end:
                await one(client, args, results)

        started = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(args.concurrency)))
        wall = time.perf_counter() - started

    ok = [r for r in results if r["ok"]]
    ttft = [r["ttft"] * 1000 for r in ok if r["ttft"] is not None]
    total = [r["total"] * 1000 for r in ok]
    statuses: dict[str, int] = {}
    for r in results:
        statuses[str(r["status"])] = statuses.get(str(r["status"]), 0) + 1
    return {
        "concurrency": args.concurrency,
        "duration_s": round(wall, 1),
        "max_tokens": args.max_tokens,
        "requests": len(results),
        "requests_per_s": round(len(results) / wall, 1),
        "error_rate": round(1 - len(ok) / max(1, len(results)), 4),
        "statuses": statuses,
        "ttft_ms": {p: round(pct(ttft, int(p[1:])), 1) for p in ("p50", "p95", "p99")} if ttft else None,
        "total_ms": {p: round(pct(total, int(p[1:])), 1) for p in ("p50", "p95", "p99")} if total else None,
        "output_tokens_per_s": round(sum(r["tokens"] for r in ok) / wall, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--key", required=True)
    ap.add_argument("--model", default="demo-8b")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--duration", type=float, default=60)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out")
    ap.add_argument("--max-error-rate", type=float, default=0.01)
    ap.add_argument("--max-ttft-p95-ms", type=float, default=500)
    args = ap.parse_args()

    summary = asyncio.run(run(args))
    print(json.dumps(summary, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)

    failures = []
    if summary["error_rate"] > args.max_error_rate:
        failures.append(f"error rate {summary['error_rate']:.2%} > {args.max_error_rate:.2%}")
    if not summary["ttft_ms"] or summary["ttft_ms"]["p95"] > args.max_ttft_p95_ms:
        failures.append(f"TTFT p95 above {args.max_ttft_p95_ms} ms")
    for f in failures:
        print("THRESHOLD FAILED:", f, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
