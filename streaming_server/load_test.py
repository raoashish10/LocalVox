#!/usr/bin/env python3
"""
Concurrency load test for the streaming inference server.

Spawns N concurrent WebSocket clients, each requesting a generation.
Reports p50/p95/p99 TTFT and end-to-end latency, plus throughput.

Usage:
    # First start the server: python server.py
    python load_test.py --clients 20 --max-tokens 64
    python load_test.py --clients 50 --max-tokens 128 --url ws://localhost:8765/generate
"""

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass

import websockets


@dataclass
class RequestResult:
    client_id: int
    ttft_ms: float
    total_ms: float
    total_tokens: int
    tokens_per_sec: float
    error: str | None = None


SAMPLE_PROMPTS = [
    "The fundamental difference between transformers and state space models is",
    "In distributed systems, the CAP theorem states that",
    "Explain how attention mechanisms scale quadratically with sequence length",
    "The key insight behind Mamba's selective scan is",
    "For real-time voice synthesis, the most critical latency bottleneck is",
]


async def run_client(client_id: int, url: str, prompt: str,
                     max_tokens: int, semaphore: asyncio.Semaphore) -> RequestResult:
    async with semaphore:
        t_start = time.perf_counter()
        ttft_ms = None
        total_tokens = 0

        try:
            async with websockets.connect(url, ping_interval=None) as ws:
                payload = json.dumps({"prompt": prompt, "max_tokens": max_tokens, "temperature": 0.8})
                await ws.send(payload)

                async for raw in ws:
                    chunk = json.loads(raw)
                    if "error" in chunk:
                        return RequestResult(client_id, 0, 0, 0, 0, error=chunk["error"])
                    if "token" in chunk and ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t_start) * 1000
                    if chunk.get("done"):
                        total_ms = (time.perf_counter() - t_start) * 1000
                        total_tokens = chunk.get("total_tokens", 0)
                        tps = chunk.get("tokens_per_sec", 0)
                        return RequestResult(client_id, ttft_ms or 0, total_ms, total_tokens, tps)

        except Exception as e:
            total_ms = (time.perf_counter() - t_start) * 1000
            return RequestResult(client_id, 0, total_ms, 0, 0, error=str(e))

    return RequestResult(client_id, 0, 0, 0, 0, error="semaphore released without result")


def pct(arr, p):
    idx = max(0, min(len(arr) - 1, int(len(arr) * p / 100)))
    return arr[idx]


async def run_load_test(url: str, n_clients: int, max_tokens: int, max_concurrency: int):
    semaphore = asyncio.Semaphore(max_concurrency)
    prompts = [SAMPLE_PROMPTS[i % len(SAMPLE_PROMPTS)] for i in range(n_clients)]

    print(f"Launching {n_clients} clients (max {max_concurrency} concurrent) → {url}")
    t_wall = time.perf_counter()

    tasks = [
        run_client(i, url, prompts[i], max_tokens, semaphore)
        for i in range(n_clients)
    ]
    results = await asyncio.gather(*tasks)
    wall_sec = time.perf_counter() - t_wall

    errors = [r for r in results if r.error]
    ok = [r for r in results if not r.error]

    if errors:
        print(f"\n{len(errors)} errors:")
        for e in errors[:5]:
            print(f"  client {e.client_id}: {e.error}")

    if not ok:
        print("All requests failed.")
        return

    ttfts = sorted(r.ttft_ms for r in ok)
    totals = sorted(r.total_ms for r in ok)
    tps_list = [r.tokens_per_sec for r in ok]
    total_tokens_generated = sum(r.total_tokens for r in ok)

    print(f"\n{'='*55}")
    print(f"  Clients:          {n_clients}  ({len(ok)} ok, {len(errors)} failed)")
    print(f"  Max concurrency:  {max_concurrency}")
    print(f"  Max tokens/req:   {max_tokens}")
    print(f"  Wall time:        {wall_sec:.2f}s")
    print(f"  Total tokens gen: {total_tokens_generated:,}")
    print(f"  System throughput:{total_tokens_generated / wall_sec:,.0f} tok/s")
    print(f"{'='*55}")
    print(f"  TTFT (time-to-first-token):")
    print(f"    p50 = {pct(ttfts, 50):.1f} ms")
    print(f"    p95 = {pct(ttfts, 95):.1f} ms")
    print(f"    p99 = {pct(ttfts, 99):.1f} ms")
    print(f"  End-to-end latency:")
    print(f"    p50 = {pct(totals, 50):.1f} ms")
    print(f"    p95 = {pct(totals, 95):.1f} ms")
    print(f"    p99 = {pct(totals, 99):.1f} ms")
    print(f"  Per-client tok/s: {statistics.mean(tps_list):.1f} avg")
    print(f"{'='*55}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="ws://localhost:8765/generate")
    parser.add_argument("--clients", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--max-concurrency", type=int, default=0,
                        help="0 = unlimited (all clients at once)")
    args = parser.parse_args()

    max_conc = args.max_concurrency or args.clients
    asyncio.run(run_load_test(args.url, args.clients, args.max_tokens, max_conc))


if __name__ == "__main__":
    main()
