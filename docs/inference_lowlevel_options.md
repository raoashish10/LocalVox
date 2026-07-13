# Adding genuinely low-level / kernel-level inference work to LocalVox

Research report — tailored to Apple **M2, 8GB unified memory, 10-core GPU (Metal 4)** and to the
components that actually ship in the LocalVox voice path. Read-only; nothing in the repo was modified.

**Headline:** the strongest *kernel-level* artifact for this project is a **custom selective-scan /
parallel-prefix Metal kernel** (`mx.fast.metal_kernel`), and it can now live **inside a shipping feature**
— an experimental **SSM/Mamba TTS backend** selectable next to `kokoro`/`piper`. A pretrained MLX vocoder
(`vocos-mlx`) removes the hardest part of that backend. Be honest, though: such a backend will **not beat
Kokoro 82M or Piper on quality or latency** for LocalVox's short sentences — its value is the
kernel-engineering + architectural showcase, not a product win. For the biggest *practical* payoff per hour
on 8 GB, quantizing Parakeet is still the better bet. Details and ranking below.

---

## 0. What I verified in the repo, the venv, and 2026 research

**Hardware (confirmed via `system_profiler`):** Apple M2, 8 CPU cores (4P+4E), **10-core GPU**, **8 GB**
unified memory, Metal 4. Memory-constrained box; training on it is impractical (train off-box, infer on M2).

**Shipping stack (confirmed by reading source + venv):**
- **STT (default): Parakeet TDT 0.6B v2 via `parakeet-mlx` 0.5.2 / MLX 0.32.0 / Metal**, bf16, **~1.2 GB
  resident** (per `server.py`). Primary always-on model.
- STT fallback: faster-whisper (CTranslate2, CPU int8). **TTS: Kokoro 82M (PyTorch/MPS, 24 kHz)** and
  **Piper (ONNX/CPU, 22 kHz)**. VAD: Silero (ONNX). Speaker ID: Resemblyzer (CPU).
- **LLM: remote Claude Haiku — NOT local** (so KV-cache / paged-attention / speculative-decoding have no
  local model to attach to).

**TTS backend interface (confirmed in `voice_agent/tts.py`) — the drop-in contract:**
subclass `TTSModel`, implement `_stream_native(text, voice, stop_event) -> Generator[np.ndarray]` yielding
float32 at `NATIVE_RATE`; the base `stream()` resamples to 24 kHz and honours `stop_event`. Register in
`_model_instances` + `MODEL_META`. **Adding a backend is architecturally trivial — the model is the work.**

**MLX capabilities confirmed present in *this* venv (not just docs):**
- `mx.fast.metal_kernel` → **True** (JIT custom Metal kernels).
- `mx.quantize` / `mlx.nn.quantize` → **True** (affine + mxfp4/mxfp8/nvfp4; `group_size`, `bits`).
- `mx.metal.start_capture` / `stop_capture` → **True** (GPU trace → Xcode / Instruments).

**Two repo findings that de-risk kernel work:**
1. **Parakeet-MLX already hand-writes custom Metal kernels.** `parakeet_mlx/attention.py` ships
   `local_qk_perf` and `local_pv_matmul` (`mx.fast.metal_kernel`, templated dtype/window/dim, hand-unrolled
   reductions) for banded local attention. A concrete, in-repo reference for `mx.fast.metal_kernel` idioms.
2. **The Parakeet log-mel front-end is a ~12-op MLX chain** (`audio.py::get_logmel`) — a clean fusion
   target on the STT hot path (runs every utterance + every ~800 ms partial, per `ARCHITECTURE.md §3`).

**SSM/Mamba TTS — honest 2026 state (grounded, see Sources):**
- **A pretrained MLX vocoder exists: `vocos-mlx`** (`lucasnewman/vocos-mel-24khz`) — mel → **24 kHz**
  waveform, runs on Apple Silicon via MLX. This is the crucial unlock: **the vocoder stage is solved
  off-the-shelf**, so an SSM-TTS backend only needs an SSM **acoustic model** (phonemes → mel), which is
  exactly where the selective-scan kernel lives.
- **Real SSM-TTS systems exist but are heavy research code, not M2 drop-ins.** MambaVoiceCloning (MVC,
  2026, code released) is a fully-SSM *conditioning* stack (Bi-Mamba text encoder 21M, Temporal Bi-Mamba,
  Expressive Mamba) — but it drives a **fixed StyleTTS2 diffusion decoder** that dominates latency (54%);
  the authors note "full deployment would require a more capable device." MVC only *modestly* beats
  StyleTTS2 (MOS 4.22 vs 4.15) and needs that diffusion decoder to do it. Samsung's INTERSPEECH-2025
  "Mamba streaming acoustic model with depthwise RVQ decoding" confirms Mamba acoustic models are a real,
  on-device-oriented design. Waveform-domain SSMs exist too (Wave-U-Mamba super-res, CleanUMamba denoise),
  but **there is no off-the-shelf pretrained Mamba *vocoder* or lightweight Mamba TTS you can just download
  and run.** Building one is a from-scratch (train-it-yourself) effort.

**The blunt truth about SSM-TTS on this project:** Mamba's headline win is *linear time in sequence
length* — a **long-sequence** advantage. A single TTS sentence is **short** (a few hundred mel frames), so
the asymptotic benefit does not materialize, and mature, distilled Kokoro (StyleTTS2) / Piper (VITS) will
**not** be beaten on latency or quality by a solo-trained-from-scratch SSM. So pursue SSM-TTS for the
**kernel showcase + "I put an SSM on the real voice path" narrative**, not to win the TTS bake-off.

**On the old `mamba_benchmark/`:** deleted in commit `9d4495d` as "unrelated to the voice agent." Its
`selective_scan` was a naive Python `for`-loop — which is why its own results show Mamba **~20× slower**
than the transformer on MPS (205 ms vs 9.5 ms at L=256). That code is the perfect *starting point* to
harvest for the kernel work below, now that it re-enters the project through the TTS door.

---

## 1. Ranked shortlist

| # | Option | Truly kernel-level? | Effort | Payoff on M2/8GB | Ties to shipping path |
|---|--------|---------------------|--------|------------------|------------------------|
| **1** | **Custom selective-scan Metal kernel, delivered inside an experimental SSM/Mamba TTS backend** (Stage A: kernel+benchmark; Stage B: the backend) | **Yes — the purest kernel showcase** | **Weekend (Stage A)** → **multi-week (Stage B)** | Kernel: real & measurable. Backend: experimental, won't beat Kokoro/Piper | **Yes — a shipping TTS backend** |
| **2** | **MLX 4-bit/8-bit quantization of Parakeet + rigorous WER/latency/memory** | No — library call; rigor is the substance | Weekend–1 wk | **Highest practical win** (~1.2 GB → ~0.35 GB, faster) | Direct (default STT) |
| **3** | **Fused `mx.fast.metal_kernel` on the Parakeet path** (log-mel fusion; stretch: flash-style banded attention) | **Yes — hand-written Metal** | Weekend → multi-wk | Bounded but real + clean microbenchmark | Direct (default STT) |

**Recommendation depends on the goal — and the owner has signalled the SSM/kernel goal:**

- **If the priority is the SSM-on-the-voice-path kernel showcase (what you asked for): do Option 1.**
  Start with **Stage A** — the selective-scan Metal kernel + a rigorous 3-way benchmark — which is a
  **weekend**, stands on its own as a kernel-level artifact, and reuses your old `mamba.py` code. Then, if
  you want the narrative payoff, invest the **multi-week** Stage B to wrap it in a real (experimental)
  `ssm` TTS backend using `vocos-mlx` for the vocoder. Be upfront in the writeup that it's experimental.
- **If the priority is the biggest defensible win per hour on 8 GB: do Option 2 first** (and it doubles as
  the benchmarking harness for everything else). **Option 3** is the lower-risk kernel alternative to
  Option 1 if the SSM training effort feels too heavy.

My concrete advice: **Option 1 Stage A + Option 2**, in a weekend each. That gives you (a) the single most
impressive *kernel* artifact and (b) the single most impressive *practical* result, cheaply — then decide
whether Stage B (the full SSM-TTS backend) is worth the multi-week push based on how Stage A's numbers land.

---

## 2. The options in detail

### Option 1 — Selective-scan Metal kernel inside an experimental SSM/Mamba TTS backend ★ the SSM path

**The pipeline you'd ship (drop-in `TTSModel`):**
`phonemes → [SSM/Mamba acoustic model: phoneme+duration → mel, in MLX]  →  [vocos-mlx: mel → 24 kHz PCM]  →  stream()`
The **selective scan is the acoustic model's performance-critical inner op**, and you replace the naive
scan with a hand-written `mx.fast.metal_kernel` parallel scan. Phonemization can reuse the stack's existing
espeak/misaki path (Kokoro already pulls it in); the vocoder is pretrained (`vocos-mlx`); so the *only*
model you must build/train is the SSM acoustic model.

**Stage A — the kernel (weekend, self-contained, do this first).**
Implement the Mamba selective-scan recurrence `h_k = dA_k ⊙ h_{k-1} + dB_k` as a **parallel associative
scan** (Blelloch) in a single `mx.fast.metal_kernel`, and benchmark **three** implementations on the same
inputs to make the library-vs-kernel distinction explicit and measurable:
1. **Naive sequential loop** (your old `mamba_benchmark` scan — the slow baseline).
2. **Pure-MLX Blelloch scan** (library-level parallel scan, à la `alxndrTL/mamba.py`'s `pscan.py`).
3. **Custom fused Metal scan kernel** (kernel-level — the artifact).
Verify all three are numerically equal (max-abs-err), then plot speed vs sequence length. This is the
crown-jewel kernel result and needs **no trained model** to produce.

**Stage B — the backend (multi-week, the narrative payoff).**
Build a small SSM acoustic model (phoneme+duration → 80-bin mel, LJSpeech), **train it off-box** (Colab/
rented GPU — the M2 is too weak to train), then wire: phonemizer → SSM acoustic model (using the Stage-A
kernel as its scan) → `vocos-mlx` → `TTSModel._stream_native`. Register as `"ssm"` in `_model_instances`.
Alignment/duration is the fiddly part (use a simple external aligner or a length regulator).

**Minimal-viable vs full effort (honest):**
- **Kernel-only MVP (weekend):** Stage A. A benchmarked custom Metal selective-scan kernel. Ships as a
  standalone `benchmarks/` artifact even before any TTS.
- **"It makes noise" MVP (~1–2 wks on top):** Stage-A kernel + a *toy/undertrained* SSM acoustic model +
  **Griffin-Lim** (zero-training) or `vocos-mlx` for mel→wav, wired into `tts.py`. Intelligible-ish,
  robotic. Proves the kernel is on a real backend's critical path.
- **Credible experimental backend (multi-week):** properly train the SSM acoustic model on LJSpeech,
  use `vocos-mlx`, tune. Still **below Kokoro/Piper**, but a legitimate selectable backend.
- **Match/beat Kokoro/Piper:** effectively a research project (see MVC needing a diffusion decoder). **Not
  realistic solo in a reasonable timeframe. Don't promise it.**

**What it demonstrates.** The highest-ceiling item for an inference-infra audience: you can take a
*sequential recurrence* and *parallelize it on the GPU* with a hand-written associative-scan kernel — the
exact "hardware-aware selective scan" idea from the Mamba paper — and land it inside a real serving path.
Bonus breadth: SSM architecture + vocoder integration + a clean library-vs-kernel benchmark.

**Difficulty & time.** Stage A: **1 weekend** (associative scan is subtle but small; you have PyTorch/MLX
references). Stage B: **multi-week** (training + alignment + integration), and the M2 forces off-box
training. Highest-effort option here.

**Expected measurable payoff.** *Kernel:* real speedup over the naive loop, and a meaningful speedup over
the pure-MLX Blelloch scan at longer L — a clean, honest microbenchmark. *Backend latency:* **do not expect
to beat Kokoro/Piper** — TTS sentences are short, so SSM's asymptotic edge doesn't show; frame it as
"comparable-order latency, experimental quality," not a win.

**Kernel-level vs library-level.** **The purest kernel-level option** — you hand-write the parallel scan,
and the 3-way benchmark literally quantifies the library (pure-MLX) vs kernel (Metal) gap.

---

### Option 2 — MLX low-bit quantization of Parakeet, measured properly ★ best practical win / do first

**What you'd build.** Quantize Parakeet with `mlx.nn.quantize` (affine int4/int8; optionally mxfp4), sweep
`bits ∈ {4,8}` × `group_size ∈ {32,64,128}`, and report **WER** (LibriSpeech `test-clean` subset),
**p50/p95 latency**, and **peak memory** (`mx.get_peak_memory`) as a Pareto table.

**What it demonstrates / payoff.** The daily bread of inference infra: an accuracy/latency/memory tradeoff,
*measured*. On 8 GB it's concrete — Parakeet **~1.2 GB → ~0.35 GB** at int4, freeing headroom contended by
Kokoro + the Whisper fallback + browser + OS, typically **faster** decode from reduced memory traffic, at a
small *quantified* WER cost. Public MLX-audio numbers back the shape (4-bit ASR at 222× real-time / 384 MB;
a 5-bit ASR MLX model beating Whisper-v3-turbo on WER using ~600 MB less than 8-bit). Subtlety to show you
get it: keep embeddings / final projection / norms higher-precision and measure the WER cliff.

**Difficulty & time.** **1 weekend** for the sweep + WER harness. **How it plugs in:** drop-in for the
default STT backend, selectable next to `STT_BACKEND`. Most *shippable* item here.

**Kernel-level vs library-level.** **Library-level** (`nn.quantize` + MLX's already-excellent
`quantized_matmul` Metal kernel). Substance is the measurement rigor. Don't rewrite `quantized_matmul` —
you'd lose to the built-in; leave the kernel credential to Options 1/3.

---

### Option 3 — Fused `mx.fast.metal_kernel` on the Parakeet STT path ★ lower-risk kernel alternative

**What you'd build.** Profile Parakeet (`mx.metal.start_capture` → Xcode Metal System Trace), then fuse the
hottest self-contained op. **Tractable target:** the `get_logmel` tail (complex-magnitude → power →
mel-filterbank matmul → `log` → per-feature normalize) into one/two kernels; verify bit-closeness vs the op
chain and `librosa`. **Stretch:** a flash-attention-style fused *banded local attention* kernel that keeps
scores in threadgroup memory instead of materializing `(B,H,S,2w+1)` — directly extends the two kernels
already in `attention.py`.

**What it demonstrates / payoff.** Profile → find bottleneck → write GPU code → prove speedup + parity.
*Honest payoff:* the mel front-end is a small fraction of end-to-end STT (the Conformer encoder dominates),
so the fused-mel win is a clean **microbenchmark** + modest end-to-end delta — benchmark against an
`mx.compile`'d op-chain (not just eager) or you'll overstate it. The *large* number would come from the
flash-style attention kernel, if you invest the weeks. **Difficulty:** profiling ½ day; fused mel 1 weekend;
flash-style attention 1–3 weeks. **Plugs in** cleanly (gate `get_logmel` behind an env flag).

**Kernel-level vs library-level.** **Truly kernel-level.** (Skip a custom RMSNorm/LayerNorm — MLX already
ships fused `mx.fast.rms_norm` / `mx.fast.layer_norm`.)

---

## 3. Concrete first step for the #1 recommendation (Option 1, Stage A)

Goal of one weekend: a committable `benchmarks/ssm_scan/` artifact — a custom Metal selective-scan kernel,
numerically verified, benchmarked 3 ways. No training, no TTS yet.

1. **Harvest the reference (½ day).** Pull your old `selective_scan` (recoverable at
   `git show 9d4495d^:mamba_benchmark/models/mamba.py`) as the naive-loop baseline, and port the
   selective-scan **inputs** (`u, delta, A, B, C, D` → discretized `dA`, `dB`) into MLX arrays.
2. **Pure-MLX Blelloch scan (½ day).** Implement the associative scan with the Mamba operator
   `(a1,b1)∘(a2,b2) = (a1·a2, a2·b1 + b2)` in pure `mx` ops (reference: `alxndrTL/mamba.py::pscan.py`).
   This is the *library-level* baseline.
3. **Custom Metal scan kernel (1–1.5 days).** Write the same scan as one `mx.fast.metal_kernel` — one
   threadgroup per (batch·channel) row, sequence in threadgroup memory, up-sweep/down-sweep in shared
   memory. Copy the ergonomics (templated `T`/dims, `*_shape` indexing, threadgroup sizing) straight from
   `parakeet_mlx/attention.py::matmul_pv`.
4. **Verify + benchmark (½ day).** Assert all three match (max-abs-err < 1e-3); sweep L ∈ {128…4096}; plot
   latency + throughput. Reuse the percentile/warmup methodology from your old `benchmark.py`.
5. **Write it up (½ day).** One page: the operator, why the recurrence is associative, the three curves,
   and the library-vs-kernel gap. End with "next: wrap as an `ssm` TTS backend via `vocos-mlx`."

**Then (optional, multi-week) Stage B:** train a small phoneme→mel SSM on LJSpeech off-box, wire
phonemizer → SSM (Stage-A kernel) → `vocos-mlx` → `TTSModel`, register `"ssm"` alongside `kokoro`/`piper`,
and label it experimental in the UI.

---

## 4. Also-rans (evaluated, deliberately not in the top 3)

- **Port MambaVoiceCloning / a full SSM-TTS to MLX as-is.** Reference-quality but the **StyleTTS2 diffusion
  decoder** it needs is heavy and PyTorch; porting it to MLX for 8 GB is a large effort with an uncertain
  latency story. Study it for architecture; don't try to run it as the backend.
- **Custom fused RMSNorm/LayerNorm.** Skip — MLX already ships fused versions.
- **KV-cache / paged attention / speculative decoding.** No local transformer to attach to (LLM is remote;
  Parakeet's TDT decoder is a lightweight label/duration head over short utterances). No surface here.
- **CTranslate2 quantization of the Whisper fallback.** Low leverage — Whisper is only the fallback and CT2
  int8 is already default. Quantizing the *primary* (Parakeet, Option 2) has a far higher ceiling.
- **ANE/CoreML port of Parakeet (ANE vs MLX-GPU vs CPU, incl. power).** Differentiated Apple-stack breadth
  (FluidAudio compiles Parakeet to CoreML/ANE; reports suggest MLX runs ~2.6× slower than the CoreML
  equivalent), but it's systems/porting, not kernel-level, and ANE conversion is finicky. Good later axis.

---

## 5. Bottom line

- **The SSM path you want, done right:** **Option 1, Stage A** — a custom selective-scan **Metal kernel**
  benchmarked against naive-loop and pure-MLX scans (**one weekend**, standalone, reuses your Mamba code).
  It is the purest kernel-level artifact here. Then **Stage B** (multi-week) wraps it in an experimental
  `ssm` TTS backend using **`vocos-mlx`** for the vocoder — a real drop-in alongside `kokoro`/`piper`.
  **Say plainly that it's experimental and won't beat Kokoro/Piper** (short TTS sequences negate SSM's
  linear-time edge; solo-trained quality trails mature models). The win is kernel-engineering + SSM breadth.
- **Biggest practical win per hour on 8 GB:** **Option 2** — int4 Parakeet, measured on WER + latency +
  memory. Do it first; it's also your benchmarking harness.
- **Lower-risk kernel alternative if SSM training is too heavy:** **Option 3** — fused Metal kernel on the
  Parakeet mel path (in-repo `attention.py` precedent).
- Always benchmark kernels against an `mx.compile`'d / pure-MLX baseline, not just an eager loop, or the
  numbers overstate the kernel's value.

---

## Sources (primary docs preferred)

- MLX custom Metal kernels (API, JIT, grid/threadgroup, templates): https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html
- `mlx.core.fast.metal_kernel` reference: https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.fast.metal_kernel.html
- MLX Metal debugger / `mx.metal.start_capture` → Xcode trace: https://ml-explore.github.io/mlx/build/html/dev/metal_debugger.html
- Xcode Metal System Trace / capturing a Metal workload: https://developer.apple.com/documentation/xcode/capturing-a-metal-workload-in-xcode
- MLX quantization (`quantize`, `quantized_matmul`, group_size/bits/modes): https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html and https://ml-explore.github.io/mlx/build/html/python/nn/_autosummary/mlx.nn.quantize.html
- MLX-audio (ASR quantization + real-time-factor / peak-memory numbers): https://blaizzy.github.io/mlx-audio/
- `vocos-mlx` (pretrained MLX vocoder, mel→24 kHz — solves the SSM-TTS vocoder stage): https://pypi.org/project/vocos-mlx/ and model: https://huggingface.co/charactr/vocos-mel-24khz
- MambaVoiceCloning (fully-SSM TTS conditioning; needs StyleTTS2 diffusion decoder; code released): https://arxiv.org/abs/2604.00292 and https://github.com/sahilkumar15/MVC
- "Exploring the Capability of Mamba in Speech Applications" (SSM for TTS/ASR/separation survey): https://arxiv.org/pdf/2406.16808
- Samsung INTERSPEECH 2025 — Mamba streaming TTS acoustic model (on-device): https://research.samsung.com/blog/-INTERSPEECH-2025-Efficient-Streaming-TTS-Acoustic-Model-with-Depthwise-RVQ-Decoding-Strategies-in-a-Mamba-Framework
- Wave-U-Mamba (SSM waveform-domain speech model): https://arxiv.org/html/2409.09337
- `alxndrTL/mamba.py` — MLX Blelloch parallel scan (`pscan.py`), the pure-MLX baseline for the benchmark: https://github.com/alxndrTL/mamba.py
- `parakeet-mlx` (the shipping STT library; source of the in-repo Metal kernels): https://github.com/senstella/parakeet-mlx
- Whisper quantization study (WER vs bits): https://arxiv.org/pdf/2503.09905
- FluidAudio / Parakeet→CoreML→ANE framing (also-ran ANE option): https://macparakeet.com/blog/whisper-to-parakeet-neural-engine/
