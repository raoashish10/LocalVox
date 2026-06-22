#!/usr/bin/env python3
"""
Low-latency token-streaming inference server over WebSocket.

Architecture:
  - FastAPI + websockets for the transport layer
  - HuggingFace GPT-2 (small) loaded once at startup, shared across requests
  - Each WebSocket connection gets a streaming generator; tokens are sent
    immediately as they are sampled (greedy or top-p)
  - /metrics endpoint exposes per-request latency histograms (p50/p95/p99)

Wire protocol (text frames):
  Client → Server:  JSON {"prompt": "...", "max_tokens": 200, "temperature": 0.8}
  Server → Client:  JSON {"token": "...", "index": N, "latency_ms": X}  (per token)
                    JSON {"done": true, "total_tokens": N, "ttft_ms": X, "total_ms": X}
                    JSON {"error": "..."} on failure

Run:
    python server.py
    python server.py --model gpt2-medium --port 8765 --workers 4

Benchmark:
    python load_test.py --clients 50 --prompt-len 64 --max-tokens 128
"""

import argparse
import asyncio
import json
import logging
import statistics
import time
from collections import deque
from typing import AsyncIterator

import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

app = FastAPI(title="Streaming Inference Server")

# ---------------------------------------------------------------------------
# Global model state (loaded once at startup)
# ---------------------------------------------------------------------------

_model: AutoModelForCausalLM | None = None
_tokenizer: AutoTokenizer | None = None
_device: str = "cpu"
_request_latencies: deque[dict] = deque(maxlen=10_000)


@app.on_event("startup")
async def load_model():
    global _model, _tokenizer, _device
    model_name = app.state.model_name if hasattr(app.state, "model_name") else "gpt2"

    _device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    log.info(f"Loading {model_name} on {_device}…")
    t0 = time.perf_counter()

    _tokenizer = AutoTokenizer.from_pretrained(model_name)
    _tokenizer.pad_token = _tokenizer.eos_token
    _model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if _device != "cpu" else torch.float32,
    ).to(_device)
    _model.eval()

    log.info(f"Model ready in {(time.perf_counter() - t0)*1000:.0f} ms  |  "
             f"params={sum(p.numel() for p in _model.parameters()):,}  |  device={_device}")


# ---------------------------------------------------------------------------
# Token streaming generator
# ---------------------------------------------------------------------------

@torch.inference_mode()
async def generate_stream(
    prompt: str,
    max_tokens: int = 200,
    temperature: float = 1.0,
    top_p: float = 0.9,
) -> AsyncIterator[dict]:
    """Yield one dict per generated token, using KV-cache for O(L) per step."""

    enc = _tokenizer(prompt, return_tensors="pt")
    input_ids: torch.Tensor = enc["input_ids"].to(_device)
    attention_mask: torch.Tensor = enc["attention_mask"].to(_device)

    generated = input_ids.clone()
    past_key_values = None
    start = time.perf_counter()
    first_token_time: float | None = None

    for idx in range(max_tokens):
        # Only feed the last token once KV-cache is warm
        model_input = generated if past_key_values is None else generated[:, -1:]
        attn_mask = torch.ones(
            (1, generated.shape[1]), device=_device, dtype=torch.long
        )

        step_start = time.perf_counter()
        out = _model(
            input_ids=model_input,
            attention_mask=attn_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        step_ms = (time.perf_counter() - step_start) * 1000

        past_key_values = out.past_key_values
        logits = out.logits[:, -1, :].float()   # (1, V)

        if temperature > 0:
            logits = logits / temperature
            # Top-p nucleus sampling
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            cumprobs = sorted_logits.softmax(-1).cumsum(-1)
            remove = cumprobs - sorted_logits.softmax(-1) > top_p
            sorted_logits[remove] = float("-inf")
            logits.scatter_(1, sorted_idx, sorted_logits)
            next_token = torch.multinomial(logits.softmax(-1), 1)
        else:
            next_token = logits.argmax(-1, keepdim=True)

        generated = torch.cat([generated, next_token], dim=1)

        if first_token_time is None:
            first_token_time = (time.perf_counter() - start) * 1000

        token_str = _tokenizer.decode(next_token[0], skip_special_tokens=True)
        yield {"token": token_str, "index": idx, "step_ms": round(step_ms, 2)}

        if next_token.item() == _tokenizer.eos_token_id:
            break

        # Yield control to event loop so other coroutines can run
        await asyncio.sleep(0)

    total_ms = (time.perf_counter() - start) * 1000
    yield {
        "done": True,
        "total_tokens": idx + 1,
        "ttft_ms": round(first_token_time or 0, 2),
        "total_ms": round(total_ms, 2),
        "tokens_per_sec": round((idx + 1) / (total_ms / 1000), 1),
    }


# ---------------------------------------------------------------------------
# WebSocket endpoint
# ---------------------------------------------------------------------------

@app.websocket("/generate")
async def ws_generate(ws: WebSocket):
    await ws.accept()
    request_start = time.perf_counter()
    try:
        raw = await ws.receive_text()
        payload = json.loads(raw)
        prompt = payload.get("prompt", "Hello")
        max_tokens = int(payload.get("max_tokens", 200))
        temperature = float(payload.get("temperature", 0.8))
        top_p = float(payload.get("top_p", 0.9))

        done_payload = None
        async for chunk in generate_stream(prompt, max_tokens, temperature, top_p):
            await ws.send_text(json.dumps(chunk))
            if chunk.get("done"):
                done_payload = chunk

        if done_payload:
            _request_latencies.append({
                "ttft_ms": done_payload["ttft_ms"],
                "total_ms": done_payload["total_ms"],
                "total_tokens": done_payload["total_tokens"],
            })

    except WebSocketDisconnect:
        pass
    except Exception as e:
        log.error(f"Error: {e}")
        try:
            await ws.send_text(json.dumps({"error": str(e)}))
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Metrics endpoint
# ---------------------------------------------------------------------------

@app.get("/metrics")
async def get_metrics():
    if not _request_latencies:
        return JSONResponse({"message": "no requests yet"})

    ttfts = sorted(r["ttft_ms"] for r in _request_latencies)
    totals = sorted(r["total_ms"] for r in _request_latencies)

    def pct(arr, p):
        return arr[int(len(arr) * p / 100)]

    return JSONResponse({
        "n_requests": len(_request_latencies),
        "ttft_ms": {"p50": pct(ttfts, 50), "p95": pct(ttfts, 95), "p99": pct(ttfts, 99)},
        "total_ms": {"p50": pct(totals, 50), "p95": pct(totals, 95), "p99": pct(totals, 99)},
        "avg_tokens": statistics.mean(r["total_tokens"] for r in _request_latencies),
    })


@app.get("/health")
async def health():
    return {"status": "ok", "device": _device, "model": getattr(app.state, "model_name", "gpt2")}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    app.state.model_name = args.model
    uvicorn.run(app, host=args.host, port=args.port, workers=args.workers, log_level="info")
