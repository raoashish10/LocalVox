# ml-infra-showcase

Three projects targeting low-latency ML inference — directly relevant to production SSM/streaming work.

---

## 1. Mamba SSM Benchmark (`mamba_benchmark/`)

Pure-PyTorch Mamba implementation benchmarked against a causal Transformer of equivalent parameter count.

### Why this matters

Mamba's core claim: the selective SSM achieves **O(L)** compute and **O(1)** memory per inference step (recurrent mode), vs Transformer's **O(L²)** attention. The "selective" part — B, C, Δ being input-dependent — lets the model gate what it keeps in state, which S4 (fixed parameters) can't do.

### Architecture

```
Input x  ──► in_proj ──► [x_inner | z]
                              │
                         conv1d (causal)
                              │
                         SiLU activation
                              │
                         x_proj ──► [Δ, B, C]      ← input-dependent (the "selective" part)
                              │
                         selective_scan(x, Δ, A, B, C)
                              │
                         × SiLU(z)    ← gated output
                              │
                         out_proj ──► y
```

Discretization (ZOH, diagonal A):
```
Ā_k = exp(Δ_k ⊗ A)        # state transition
B̄_k = Δ_k ⊗ B_k           # input projection  
h_k = Ā_k h_{k-1} + B̄_k x_k
y_k = C_k h_k + D x_k
```

### Benchmark results

Apple M-series (MPS), batch=4, Mamba=1.8M params / Transformer=5.3M params:

| Model       | SeqLen | p50 ms  | p95 ms    | tok/s    |
|-------------|--------|---------|-----------|----------|
| Mamba       | 256    | 205     | 242       | 4,985    |
| Transformer | 256    | 9.5     | 37        | 107,335  |
| Mamba       | 512    | 420     | 483       | 4,877    |
| Transformer | 512    | 11      | 67        | 180,899  |
| Mamba       | 1024   | 840     | 901       | 4,875    |
| Transformer | 1024   | 113     | 121       | 36,107   |
| Mamba       | 2048   | 1,567   | 1,712     | 5,227    |
| Transformer | 2048   | 391     | 530       | 20,941   |
| Mamba       | 4096   | 3,518   | 4,522     | 4,658    |
| Transformer | 4096   | 1,578   | **34,289**| 10,381   |

**What these numbers say:**

- At short sequences (≤ 512), Transformer wins decisively on MPS — hardware-accelerated GEMM is extremely fast, and the quadratic cost is negligible.
- At L=4096, Transformer p95 spikes to 34 seconds — MPS memory pressure from O(L²) attention. Mamba p95 stays at 4.5 s and scales linearly.
- Mamba throughput is nearly constant across sequence lengths (~5K tok/s) — a signature of the linear-time recurrence. Transformer throughput falls 10× from L=512 to L=4096.
- **Critical caveat**: this implementation uses a sequential PyTorch scan, not the CUDA parallel scan in `mamba-ssm`. The real Mamba kernel (Dao et al.) uses hardware-aware tiling and achieves 3-5× lower latency than Transformer at L≥2K on an A100. The O(L) vs O(L²) curve shape is correct; the absolute Mamba numbers here are pessimistic.
- During autoregressive inference (one token at a time), Mamba's recurrent step is O(d_state) memory — constant regardless of context length — while Transformer KV-cache grows as O(L × n_layers × d_head).

> Run `python benchmark.py --quick` to reproduce these numbers.
> Full run with accuracy: `python benchmark.py --train-steps 300`

### Synthetic tasks

- **CopyingTask**: reproduce prefix tokens at the end of a long sequence — tests long-range compression
- **SelectiveCopyTask**: copy only marked tokens — isolates the selective gating mechanism
- **AssociativeRecall**: retrieve a value by key from in-context KV pairs — standard SSM evaluation

### Key tradeoff

Mamba wins at **inference throughput** (recurrent mode, constant memory per step) and long sequences.
Transformer wins on **parallel training** (all positions computed simultaneously via attention).
At sequence lengths < 512 on modern hardware, the Transformer's batched GEMM often wins on raw FLOP throughput despite O(L²) complexity.

```
python mamba_benchmark/benchmark.py --quick          # latency only
python mamba_benchmark/benchmark.py --train-steps 300  # + accuracy
```

---

## 2. Real-Time Voice Agent (`voice_agent/`)

End-to-end voice pipeline: **Whisper STT → LangGraph (Claude Haiku) → Cartesia TTS**.

### Pipeline

```
Microphone audio
      │
      ▼
WhisperSTT.transcribe()        ← ~200-400 ms (base model, CPU)
      │  transcript: str
      ▼
LangGraph: transcribe_node → reason_node
              │                   │
              │              Anthropic API
              │              (Claude Haiku)
              │                   │ ~100-300 ms TTFT
              ▼
         response_text: str
              │
      ▼
CartesiaTTS.synthesize()       ← TTFA ~80-150 ms (sonic-2)
      │  audio bytes
      ▼
Speaker playback
```

### Latency budget

| Hop      | Target  | Notes                                      |
|----------|---------|--------------------------------------------|
| STT      | ≤ 300 ms | whisper-base CPU; faster with Cartesia STT |
| LLM      | ≤ 400 ms | Haiku p50 TTFT ~150 ms                     |
| TTS TTFA | ≤ 200 ms | Cartesia sonic-2 first chunk               |
| **Total perceived** | **≤ 900 ms** | User hears audio; generation continues in background |

The key insight: TTS is streamed. The user hears audio before the full sentence is synthesized. Perceived latency = STT + LLM_TTFT + TTS_TTFA, not STT + LLM + TTS_total.

### Setup

```bash
export CARTESIA_API_KEY=your_key
export ANTHROPIC_API_KEY=your_key

# Text mode (no microphone needed)
python voice_agent/pipeline.py --text "What is a selective state space model?"

# File mode
python voice_agent/pipeline.py --audio-file input.wav --output-dir out/ --play

# Interactive
python voice_agent/pipeline.py --interactive --turns 5 --play
```

### Tool calling + barge-in (`voice_agent/server.py` + `dashboard/`)

The multi-agent WebSocket server (`server.py` + `session.py`, driven by the
`dashboard/` Next.js UI) is a separate, more complete flow than the
`pipeline.py` CLI above — real local TTS models (Kokoro/Piper/StyleTTS2)
instead of Cartesia, LangGraph tool calling, and now VAD-driven barge-in.

**Tool calling.** `agent.py` builds a small LangGraph per agent:
`call_model → (tool_use? → tools → call_model again : done)`. Two mock
tools live in `tools.py` — `check_order_status` / `lookup_account` — backed
by local fixture dicts instead of a real API, each with a simulated
30-90ms lookup so the latency numbers mean something. Tool schemas are
converted straight from `@tool`-decorated functions to Anthropic's native
`tools=[...]` format; there's no `langchain_anthropic` dependency, just the
raw `anthropic` SDK, to avoid adding a new package two days before a demo.
The model call itself is streamed (not a single blocking `create()`) so a
barge-in can cancel it mid-generation by closing the HTTP stream instead of
just discarding its eventual result. A tool call failure (bad ID, or the
tool function raising) is caught and fed back to the model as an error
`tool_result`, so the agent apologizes instead of crashing.

**Barge-in.** The dashboard opens a second, always-on mic tap (independent
of the existing push-to-talk recorder) that streams raw 16kHz float32 PCM
over the same WebSocket via a new `mic_frame` message type. The server runs
Silero VAD (ONNX backend, `vad.py`) on that stream continuously. On a
confirmed speech-onset *while TTS is playing*, the server immediately (a)
sets the session's cancellation flag, (b) pushes an explicit `barge_in`
message so the client tears down its `AudioContext` right away rather than
waiting for the current turn to notice it's been interrupted, and (c)
starts buffering the incoming speech. When VAD sees trailing silence, the
buffered audio is transcribed (the same Whisper model as `/transcribe`) and
auto-submitted as the next turn — no button press needed for the
interruption itself.

Getting this to actually work uncovered a real bug in the *existing*
interrupt button: the WebSocket handler awaited `handle_prompt()` inline,
so it never went back to `receive_json()` until the current turn finished
— meaning `{"type": "interrupt"}` sent mid-turn just sat in the socket
buffer, arriving too late to do anything. Turns now run as background
`asyncio.Task`s so the receive loop stays responsive during playback. This
wasn't optional cleanup; barge-in cannot work at all without it.

**Known limitations:**
- **Feedback risk.** The barge-in mic tap and TTS playback both use the
  real microphone/speakers. On a laptop with open speakers, the TTS audio
  itself can be picked up as "the user talking" and self-trigger a
  barge-in. `echoCancellation`/`noiseSuppression` constraints are set, but
  they don't fully solve this — **use headphones for the live demo.**
- **No debounce on VAD.** It fires on Silero's own hysteresis with no
  extra confirmation layer, trading a bit of false-positive risk (a cough,
  a loud click) for lower detection latency. Detection itself is fast in
  practice — offline testing against synthesized speech in this sandbox
  fired a speech-start event after ~64ms of audio.
- **Kokoro's chunk granularity.** Kokoro's TTS streams roughly one chunk
  per sentence, and each agent turn is capped at one sentence anyway — so
  for Kokoro specifically, "stop mid-chunk" in practice means "stop before
  the sentence starts or after it's already fully queued," not truly
  mid-word. This doesn't affect the *user-perceived* stop latency, though:
  the client closes its `AudioContext` immediately on the `barge_in`
  message rather than waiting for the server-side chunk stream to notice
  anything, so audible playback still stops in well under 100ms regardless
  of TTS chunk size. StyleTTS2's ~100ms chunking and Piper's native
  streaming don't have this limitation.
- **`ScriptProcessorNode`, not `AudioWorklet`.** Deprecated but doesn't
  need a separate worklet module file to load — simpler to get working
  reliably in two days. Still supported in all current major browsers.
- **Not verified against a real Claude API key or real microphone/speaker
  hardware in the sandbox this was built in** — see the verification notes
  in the PR/commit description for exactly what *was* and wasn't exercised
  end-to-end.

---

## 3. Streaming Inference Server (`streaming_server/`)

FastAPI + WebSocket token-streaming server with KV-cache, p50/p95/p99 metrics, and a concurrency load tester.

### Design

- **Single model process**: model loaded once at startup, shared across all WebSocket connections via Python's GIL-released inference path
- **KV-cache**: after the prompt is processed, only the last token is fed per step — O(1) memory growth per step
- **Streaming**: each token is pushed over the WebSocket as it's sampled; client sees TTFT without waiting for full generation
- **Metrics**: rolling p50/p95/p99 TTFT and end-to-end latency at `/metrics`

### Wire protocol

```
Client → Server:  {"prompt": "...", "max_tokens": 200, "temperature": 0.8}
Server → Client:  {"token": " hello", "index": 0, "step_ms": 12.3}   ← per token
                  {"token": " world", "index": 1, "step_ms": 11.8}
                  ...
                  {"done": true, "total_tokens": 42, "ttft_ms": 95.2,
                   "total_ms": 580.1, "tokens_per_sec": 72.4}
```

### Running

```bash
# Start server
python streaming_server/server.py --model gpt2 --port 8765

# Single client
python streaming_server/client.py "Explain state space models"

# Load test: 50 concurrent clients, 128 tokens each
python streaming_server/load_test.py --clients 50 --max-tokens 128

# Metrics
curl http://localhost:8765/metrics
```

### Concurrency model

The server uses a single uvicorn worker (GIL-cooperative) for the demo. For production:
- Multiple workers behind a load balancer (each holds its own model replica)
- Or continuous batching (à la vLLM) to multiplex requests on a single GPU

---

## Install

```bash
cd ml-infra-showcase
pip install -r requirements.txt
```

The Mamba benchmark and streaming server run without any API keys.
The voice agent additionally needs `CARTESIA_API_KEY` and `ANTHROPIC_API_KEY`.
