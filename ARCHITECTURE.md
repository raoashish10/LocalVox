# LocalVox — System Architecture

- Local-first, multi-agent voice assistant: browser mic → FastAPI/WebSocket
  backend → speech detection, transcription, LLM reasoning, TTS → audio
  streamed back while the LLM is still generating.
- Local inference is the default and the differentiator (faster-whisper /
  mlx-whisper for STT, an MLX model for LLM reasoning, Kokoro / Piper for
  TTS — no network hop).
- STT, LLM, and TTS are all pluggable per session down to a cloud backend
  (Deepgram, Claude Haiku, Cartesia) — specifically so local-vs-cloud
  latency/accuracy/quality can be benchmarked head-to-head, not just
  asserted.
- Focus: inference-path latency and correctness under real conversational
  conditions (interruptions, noise, multiple speakers, brand vocab) — not a
  chat UI with a mic bolted on.

Stack: FastAPI + WebSocket · LangGraph + MLX (local) / Claude Haiku (cloud) ·
faster-whisper / mlx-whisper / Deepgram · Kokoro / Piper / Cartesia ·
Silero VAD · Resemblyzer · Next.js.

---

## 1. End-to-end flow

```mermaid
flowchart TD
    A["Browser mic<br/>16kHz PCM · single WebSocket"] --> B["Silero VAD<br/>speech onset / offset, inline"]
    B --> C["STT<br/>faster-whisper / mlx-whisper / Deepgram"]
    C --> D["LangGraph agent<br/>MLX (local) / Claude Haiku (cloud) · streamed · shared memory"]
    D --> E["TTS<br/>Kokoro / Piper / Cartesia, streamed"]
    E --> F["Browser playback<br/>Web Audio · sample-accurate scheduling"]

    style C fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style E fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style D fill:#AFA9EC,stroke:#534AB7,color:#26215C
```

- Teal = pluggable local/cloud backend (STT, TTS). Purple = the LLM reasoning core.
- STT also does vocab-bias hotwords + hallucination gating + speaker verification.
- `router.py` does query rewrite → LLM routing before the agent runs (§6).
- One WebSocket per session (`/session/{id}/stream`) carries everything: mic
  PCM upstream, routing/text/audio events downstream.
- Single connection (not per-request HTTP) is what makes low-latency
  streaming and barge-in possible at all.

---

## 2. Sentence-chunked streaming (LLM → TTS → UI)

- Naive pipeline (wait for full LLM response → synthesize → play) puts total
  latency on the critical path.
- `agent.py`'s `call_model` streams the Anthropic response token-by-token,
  splitting into complete sentences as they arrive (`_split_sentences`,
  regex-based, decimal-safe so "2.5" doesn't split mid-number). Each
  sentence fires `on_text_chunk` immediately.
- `session.py`'s `handle_prompt` runs the LLM call in a background thread
  while `_stream_tts_chunks` synthesizes + streams TTS per sentence in
  arrival order — sentence 2's audio starts synthesizing while sentence 3 is
  still generating.
- Client gets `text_chunk` (text, before audio exists) and `audio_chunk`
  (PCM, `text` set only on a sentence's first piece); schedules playback via
  Web Audio's sample-accurate clock (`AudioContext.currentTime` + a running
  `nextPlayTime` cursor, not `setTimeout`).
- Text reveal is synced to audio, not generation: an earlier version showed
  text the instant it was generated, well ahead of its audio. Now each
  chunk's scheduled Web Audio start time drives a `setTimeout`-pinned
  reveal, so the message bubble fills in exactly as the words are spoken.
- `turn_text` (final latency/tool metadata) never touches displayed text —
  only the audio-synced reveal does.
- Result: perceived latency = time to first sentence's audio, not full
  response; transcript animates in lockstep with what's playing.

---

## 3. Speech recognition

- **Hallucination gate, every backend.** Near-silent/noisy buffers can
  produce confident-sounding hallucinated phrases ("thank you", "you",
  "bye" — common in training data). Segment confidence (`avg_logprob`,
  `no_speech_prob`, `compression_ratio`) catches most; a denylist gated on a
  softer secondary threshold catches the rest without swallowing a genuine
  "thank you." Deepgram uses its own `confidence` score against the same
  denylist.
- **Dedicated executor for STT.** Transcription can hold a worker 1s+;
  sharing an executor with VAD let bursty transcription starve VAD and miss
  barge-in. A single-worker `ThreadPoolExecutor` isolates STT; VAD runs
  inline on the event loop (sub-millisecond per 32ms frame).
- **Live partial transcripts everywhere.** Both dictation and hands-free
  speech re-transcribe the growing buffer every ~800ms, streaming
  `partial_transcript`.

### Pluggable STT backends, chosen per session

- `server.py`'s `_transcribe_pcm_f32` dispatches per `session.stt_backend`,
  live-switchable via `set_stt_backend` (no restart), independent per session.

| Backend | Where it runs | Decode-time biasing |
|---|---|---|
| `whisper` (default) | faster-whisper small.en, CPU | `hotwords` param |
| `mlx-whisper` | same small.en model, M2 GPU (Metal/MLX), ~270ms warm vs. ~1.2–2.6s on CPU | `initial_prompt` |
| `deepgram` | cloud (Deepgram Nova) | native keyword boosting |

- Backend failure → falls back to Whisper for that one utterance + 30s
  cooldown, not a permanent disable (a load-time failure, e.g. missing
  dependency, still disables permanently — that kind won't self-heal).
- `GET /stt_backends` reports live usability (dependency/API-key checked),
  not a hardcoded list.

### Vocab bias — steering ASR toward domain vocabulary

- `build_vocab_bias` (`server.py`) assembles a per-session bias string from
  three sources, priority order: user-typed "important words," Exa-discovered
  related terms (`_exa_vocab_terms`), proper nouns auto-extracted from agent
  personas.
- Fed to the active backend's own biasing mechanism (`hotwords` /
  `initial_prompt` / keyword boosting) — only works if the decoder sees it
  before committing to text.
- Learned from testing on real speech, not synthetic clips:
  - **Biasing only helps if the acoustic model is strong enough.** Parakeet
    had no biasing mechanism, 0/3 live recovery of a branded term.
    sherpa-onnx zipformer had hotwords and passed synthetic `say`-generated
    clips, but its weaker acoustic model failed the same term live — a false
    signal that cost a full swap-and-revert cycle. Only Whisper-family
    backends and Deepgram have recovered branded terms on real voice.
    **Synthetic test clips are not sufficient ASR validation.**
  - **Short/generic bias terms backfire.** Boosting "CE" hijacked unrelated
    audio — reproduced live, Deepgram transcribed "Products." as "CE."
    `_VOCAB_MIN_TERM_LEN` filters these out before sending.

---

## 4. Barge-in

- A second, always-on mic tap streams raw PCM continuously. Silero VAD
  detects onset; `MIN_BARGE_IN_SPEECH_MS` (350ms) of *confirmed* speech —
  not just onset — is required before interrupting, filtering brief blips.
- Speech duration is measured from the buffered audio itself, not
  wall-clock since onset (mic frames arrive in bursts and can queue up).
- **Echo mitigation.** Threshold rises to 600ms while TTS audio is
  estimated audible (still generating, or estimated still playing via
  `playback_until`) vs. 350ms while the agent is just "thinking." A
  mitigation, not true AEC — that would need a shared reference signal or
  the full WebRTC audio processing module.
- **One decision point per utterance, not two independent ones.** An
  earlier version raced routing/answering against a separate
  speaker-verification decision, letting a rejected utterance still get
  answered. Now: a confirmed barge-in *defers* the actual interrupt —
  playback pauses immediately, but generation and the client's
  `AudioContext` stay alive until speaker verification finalizes.
  - Reject → playback resumes, old turn left intact.
  - Accept → `barge_in` sent (client discards buffered audio), in-flight
    stream + TTS canceled, new utterance routes as the next turn.
  - No enrolled voice yet → barge-in stays immediate.

---

## 5. Speaker verification

- An always-on mic in a shared space picks up a TV, roommate, etc. —
  unlike a hallucination, that's a *real* utterance STT transcribes
  correctly, so filtering requires knowing **who** is speaking.
- `speaker_id.py` uses Resemblyzer's `VoiceEncoder` (d-vector model) to
  enroll a voiceprint from the session's first genuine utterance, then
  checks later utterances by cosine similarity (`SIMILARITY_THRESHOLD =
  0.60`) **before** STT — a mismatch never gets transcribed, never
  triggers a barge-in, never becomes a new turn.
- Corrections found through live testing, not just unit tests:
  - **Fail open on short utterances.** Interjections below `MIN_EMBED_SEC`
    are let through unverified — false-rejecting the real user is worse
    than occasionally letting a stranger's short interjection through.
  - **Silence-trim before embedding.** Untrimmed silence collapsed
    same-/different-speaker separation (~0.94 vs ~0.57 — nearly
    indistinguishable) until run through Resemblyzer's own VAD-based
    silence-trim first (restoring ~0.85+ vs ~0.52–0.56 — a clean gap).
  - **Never enroll/EMA-update from echo-contaminated audio.** An utterance
    overlapping agent playback risks embedding the agent's own TTS voice —
    reproduced live, locked the real user out of their own session.
    `utt_during_playback` flags these for verification-only use. A minimum
    captured length (`MIN_ENROLL_AUDIO_SEC`, 2.0s) also applies.
- Voiceprint isn't frozen: every accepted, long-enough utterance nudges it
  via an exponential moving average, adapting to natural variation across a
  session.

---

## 6. Multi-agent orchestration

- **Pluggable LLM backends, chosen per session** (`llm.py`), same pattern as
  STT/TTS: `local` (default) runs a quantized instruct model on-device via
  MLX (`LOCAL_LLM_MODEL`, default `Qwen2.5-7B-Instruct-4bit` — its chat
  template supports tool calling out of the box); `claude` calls Claude
  Haiku (cloud), kept as the quality/tool-calling reference and an explicit
  opt-in. Both backends implement the same `stream_chat()` contract — raw
  text deltas via a callback, a final result whose content blocks are in
  Anthropic's `{"type": "text"/"tool_use", ...}` shape — so `agent.py`'s
  sentence-chunking, tool-calling loop, and the LangGraph checkpointer never
  need to know which backend ran a given turn. Live-switchable per session
  via `set_llm_backend`, no restart, independent per session (`GET
  /llm_backends` reports live usability the same way `/stt_backends` does).
  The local backend parses `<tool_call>{...}</tool_call>` tags out of the
  raw token stream into `tool_use` blocks (Qwen's tool-calling convention),
  holding back only enough trailing characters to keep a split tag from
  ever leaking into spoken text.
- Sessions can run multiple agents with distinct personas (`agent_factory.py`,
  `orchestrator.py`). Turns route to matching agent(s) (`router.py`,
  LLM-based classification) — skipped entirely with exactly one agent
  (saves ~1–1.5s of dead air per turn).
- Agents share running memory (`memory.py`), extracted asynchronously per
  turn — fire-and-forget, not blocking on its own Anthropic round-trip.
- **Query rewrite before routing.** The router is stateless (sees only the
  current turn), so a vague follow-up ("what about Dallas?") routes on no
  signal. `rewrite_query` resolves follow-ups into standalone queries using
  recent turn history before the router sees them. The original text still
  reaches the agent and transcript — only the routing decision uses the
  rewritten form.
- **Teammate-attributed shared history.** All agents read/write the same
  LangGraph-checkpointed thread. `agent.py` keeps a peer's answers on the
  assistant side, prefixed `[Answered by your teammate <name>]`;
  `_team_context_block` explains the convention in the system prompt.
  Earlier version remapped peer answers to the *user* role — Anthropic's
  strict-alternation merge then fused them into one message the model read
  as something the user had just said.
- Tool calling (`tools.py`: `web_search`, `get_current_datetime`,
  `calculator`) follows the standard LangGraph shape (`call_model →
  tool_use? → tools → call_model again : done`), built directly on the raw
  Anthropic SDK. The model call is streamed so a barge-in can close the
  HTTP connection mid-generation. System prompt asks for one short sentence
  before calling any tool, so there's something to say (and for TTS to
  play) while the tool runs.

---

## 7. Multi-model TTS

- `tts.py` lazy-loads TTS backends as singletons, warmed in background
  threads on startup (cloud backends skipped at warmup — no local weights,
  and warming would be a paid call).

| Model | Size | Notes |
|---|---|---|
| Kokoro 82M | 82MB | PyTorch, MPS-accelerated on Apple Silicon |
| Piper ONNX | 55MB | CPU-optimized, lowest time-to-first-audio |
| Cartesia Sonic | cloud | Industry-standard cloud TTS, needs `CARTESIA_API_KEY` |

- Every model streams raw float32 PCM at a normalized 24kHz — frontend
  playback doesn't care which backend produced it. Each agent picks its own
  model/voice live via `set_model`/`set_voice`.
- **Cartesia switched from `tts.bytes()` to `tts.sse()`.** `bytes()` buffers
  the entire synthesis before returning anything — measured 3.9s to first
  chunk on a two-sentence paragraph, defeating Sonic's ~90ms streaming
  pitch. `sse()` is the real incremental endpoint (~300ms to first chunk).
- Surfaced a reference-cycle bug: the SDK's `Stream` object holds a
  reference to its own generator; breaking out of a bare `for` loop on
  barge-in left the HTTP connection open indefinitely (confirmed: zero
  `close()` calls). The SDK's context-manager form closes it deterministically
  on every exit path.
- A barge-in during Cartesia playback still "poisons" that pooled
  connection (aborted mid-read can't be reused per HTTP/1.1 keep-alive) —
  the next call after an interrupt pays for a fresh TCP+TLS handshake. Real,
  bounded, currently un-mitigated, cloud-backend-only.
- `ttfa_ms` is TTS-only latency: clock starts when the first sentence is
  handed to TTS, not at turn creation (an earlier version silently included
  LLM generation time). Cold model-load time reported separately as
  `model_load_ms`. Surfaced per-turn in the UI as a real inference metric.

---

## 8. WebSocket protocol

**Client → server**

| Message | Purpose |
|---|---|
| `prompt` | Text-submitted turn |
| `mic_frame` | Continuous hands-free/barge-in mic stream (16kHz f32 PCM) — gated client-side by voice mode (§9) |
| `dictation_start` / `dictation_frame` / `dictation_stop` | Push-to-talk dictation |
| `interrupt` | Manual interrupt button |
| `set_voice` / `set_model` | Per-agent TTS config |
| `set_vocab` | Live-edit the session's ASR vocab bias (§3) — user terms only; Exa-discovered terms preserved across the edit |
| `set_stt_backend` | Live-switch this session's STT backend (§3) — independent per session, no restart |

**Server → client**

| Message | Purpose |
|---|---|
| `routing` | Which agent(s) matched, and why |
| `turn_start` | An agent has begun responding |
| `tool_call` | Fired the instant a tool starts executing |
| `text_chunk` | One complete sentence, sent the instant it's generated |
| `turn_text` | Full text + latency/tool metadata, once per turn |
| `audio_chunk` | One TTS audio piece; `text` set only on a sentence's first piece, for audio-synced reveal |
| `audio_pause` / `audio_resume` | Playback ducked pending barge-in confirmation, or resumed on reject (§4) |
| `audio_end` / `interrupted` | Turn lifecycle |
| `barge_in` | Interruption confirmed — discard all buffered audio immediately |
| `partial_transcript` / `user_transcript` | Live and finalized hands-free/dictation transcripts |
| `dictation_result` | Final push-to-talk transcript, once VAD detects trailing silence or the mic button is released |
| `vocab_updated` / `stt_backend_updated` | Ack for `set_vocab` / `set_stt_backend`, with the resulting active value |
| `no_match` / `error` | No agent matched the routed prompt / session-level error |

---

## 9. Voice mode

- Hands-free listening (mic tap feeding barge-in + hands-free turns) is
  gated by a single client-side flag, off by default — only "Start"/"Stop"
  clicks mutate it.
- A client-side send-gate on `mic_frame`, not a teardown of capture: the
  mic stream starts once per session on WebSocket connect and keeps
  running (push-to-talk dictation taps the same stream, no separate
  `getUserMedia`). Toggling voice mode off doesn't release the OS mic
  indicator — it just stops those frames reaching the backend.

---

## 10. Known limitations

- **Echo mitigation, not cancellation.** The barge-in threshold change (§4)
  reduces false positives but isn't real AEC — would need a shared
  reference signal or the full WebRTC audio processing module.
- **Speaker verification is heuristic, not cryptographic.** Tuned to fail
  open on ambiguous cases (§5); a stranger's short interjection can still
  occasionally get through. A UX feature, not an access-control mechanism.
- **`ScriptProcessorNode`, not `AudioWorklet`,** for the mic tap —
  deprecated but needs no separate worklet module, still supported in all
  current major browsers.
- **A barge-in "poisons" the current Cartesia connection** — a one-time
  fresh-handshake cost per interrupt (§7), not a leak, cloud-TTS-only.
- **Synthetic test audio is not sufficient validation for ASR changes** —
  proven twice: a `say`-generated clip passed a candidate STT backend's
  hotword test, and that backend still failed the same term on real voice
  (§3). Any future STT change needs live validation.

---

## Running locally

```bash
make install   # venv + backend deps + frontend deps
make dev       # backend (:8000) + frontend (:3000) together
```

- No API key is required by default — `LLM_BACKEND` defaults to `local`
  (MLX, Apple Silicon only). `ANTHROPIC_API_KEY` is only needed to use the
  `claude` LLM backend (and optionally `EXA_API_KEY` for web search / vocab
  bias enrichment) — put it in a repo-root `.env`.
- Optional cloud backends, purely additive — any session can still choose
  the local default: `ANTHROPIC_API_KEY` unlocks `claude` LLM,
  `DEEPGRAM_API_KEY` unlocks `deepgram` STT, `CARTESIA_API_KEY` unlocks
  `cartesia` TTS.
- `LLM_BACKEND` (`local` / `claude`) sets the process-wide default; `STT_BACKEND`
  (`whisper` / `mlx-whisper` / `deepgram`) likewise. Both are per-session
  overridable live via their respective selectors (§3, §6). `LOCAL_LLM_MODEL`
  overrides the local backend's MLX model (default `Qwen2.5-7B-Instruct-4bit`).
