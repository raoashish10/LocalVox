#!/usr/bin/env python3
"""
Simple WebSocket client for the streaming inference server.
Prints tokens as they arrive and reports TTFT + throughput.

Usage:
    python client.py "Tell me about state space models"
    python client.py --max-tokens 100 --temperature 0.9 "Once upon a time"
"""

import argparse
import asyncio
import json
import sys
import time

import websockets


async def stream(url: str, prompt: str, max_tokens: int, temperature: float):
    print(f"\nPrompt: {prompt!r}\n{'─'*50}\n", flush=True)

    t_connect = time.perf_counter()
    async with websockets.connect(url, ping_interval=None) as ws:
        await ws.send(json.dumps({
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }))

        first = True
        async for raw in ws:
            chunk = json.loads(raw)
            if "error" in chunk:
                print(f"\nServer error: {chunk['error']}", file=sys.stderr)
                break
            if "token" in chunk:
                if first:
                    ttft = (time.perf_counter() - t_connect) * 1000
                    first = False
                print(chunk["token"], end="", flush=True)
            if chunk.get("done"):
                d = chunk
                print(f"\n\n{'─'*50}")
                print(f"  TTFT:            {ttft:.0f} ms")
                print(f"  Total:           {d['total_ms']:.0f} ms")
                print(f"  Tokens:          {d['total_tokens']}")
                print(f"  Throughput:      {d['tokens_per_sec']} tok/s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", nargs="?", default="Explain SSM models in one paragraph")
    parser.add_argument("--url", default="ws://localhost:8765/generate")
    parser.add_argument("--max-tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()
    asyncio.run(stream(args.url, args.prompt, args.max_tokens, args.temperature))


if __name__ == "__main__":
    main()
