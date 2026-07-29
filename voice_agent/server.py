"""
FastAPI server.

REST:
  GET  /models                   — list available TTS models + voices
  GET  /tools                    — list tools every agent can call mid-turn
  POST /session/start            — parse agent definitions, return session spec
  WS   /session/{id}/stream      — bidirectional event stream

Client → server (WS JSON):
  {"type": "prompt",    "text": "..."}
  {"type": "set_voice", "agent_id": "...", "voice": "..."}
  {"type": "set_model", "agent_id": "...", "model_id": "..."}
  {"type": "interrupt"}
  {"type": "mic_frame", "audio": "..."(b64 float32 PCM, 16kHz mono)}
    — continuous mic stream for VAD-driven hands-free turns; sent whenever
      the client's mic monitoring is active (see dashboard). Speech detected
      while a turn is in flight (thinking/speaking) is a barge-in — it
      interrupts and replaces the turn. Speech detected while idle is just
      the user's next turn, captured and auto-submitted with no button press.
      Once confirmed (see MIN_BARGE_IN_SPEECH_MS), the growing buffer is also
      re-transcribed every ~800ms and streamed back as "partial_transcript",
      same live-updating behavior as dictation — finalized into
      "user_transcript" once VAD sees trailing silence. The session's first
      genuine utterance enrolls a voiceprint (see speaker_id.py); every later
      one is checked against it, and non-matching speech (a TV, a roommate,
      anyone else in the room) is dropped before it ever reaches Whisper.
  {"type": "dictation_start"}
    — user pressed the mic button to dictate a prompt; resets the rolling
      transcription buffer.
  {"type": "dictation_frame", "audio": "..."(b64 float32 PCM, 16kHz mono)}
    — continuous mic stream while dictating; the server re-transcribes the
      growing buffer every ~800ms and streams back partial text so the UI
      updates live, without waiting for the user to stop talking. VAD also
      watches this stream and auto-finalizes ("dictation_result") the instant
      it detects a trailing pause, so the mic doesn't have to be clicked off.
  {"type": "dictation_stop"}
    — user released the mic button; server runs one final transcription
      over the full buffer and replies with "dictation_result". (Usually
      redundant with the VAD auto-finalize above, but still the manual escape
      hatch — and the buffer is capped at 15s regardless as a safety net.)

Server → client (WS JSON):
  {"type": "routing",     "agent_id", "agent_name", "reason"}
  {"type": "turn_start",  "agent_id", "agent_name", "turn_id"} — turn_id is a fresh uuid per
                                         agent-response; the client should remember the latest
                                         one and drop any later "audio_chunk" whose turn_id
                                         doesn't match — a canceled turn's TTS task can still
                                         have chunks in flight after the *next* turn_start
                                         already fired (interrupt only waits ~2s for the old
                                         task to wind down), so arrival order alone isn't a
                                         safe way to tell current audio from stale audio.
  {"type": "tool_call",   "agent_id", "agent_name", "tool_name"} — fired the instant a
                                         tool starts executing, ahead of "turn_text"
                                         (which carries the full list after the turn ends).
  {"type": "text_chunk",  "agent_id", "agent_name", "text"} — one complete sentence, sent
                                         the instant the LLM finishes generating it — before
                                         its TTS audio exists, let alone the rest of the
                                         response. Not meant for display timing (see
                                         "audio_chunk"'s "text" field for that) — this fires
                                         well ahead of audio and exists for consumers that
                                         want the text the moment it's generated.
  {"type": "turn_text",   "agent_id", "agent_name", "text", "latency_ms", "tool_calls"}
                                       — sent once, after all of the turn's "text_chunk"s (but
                                         not necessarily all of its audio, which may still be
                                         streaming). Carries the full text again plus metadata
                                         (latency, tool badges) for the message history — not
                                         meant to (re)create the bubble or affect its displayed
                                         text, which is revealed progressively via "audio_chunk".
  {"type": "audio_chunk", "agent_id", "agent_name", "audio"(b64), "text", "ttfa_ms",
                           "model_load_ms", "turn_id"} — one TTS chunk of one sentence; fires
                                         many times per turn (multiple sentences × multiple audio chunks
                                         each). "text" is only non-empty on the first chunk of
                                         each sentence — carries that sentence's full text so
                                         the client can reveal it exactly when that audio starts
                                         playing, instead of as soon as it was generated.
                                         ttfa_ms/model_load_ms are only nonzero on the very
                                         first audio chunk of the whole turn.
  {"type": "audio_end",   "agent_id"} — all sentences for this turn have finished playing.
  {"type": "interrupted"}
  {"type": "audio_pause"}             — speech onset detected during TTS playback; SUSPEND
                                         audio playback immediately, before the barge-in is
                                         confirmed. Followed by either "barge_in" (confirmed)
                                         or "audio_resume" (false trigger / turn ended on its own).
  {"type": "audio_resume"}            — the paused onset was not a real barge-in; RESUME
                                         (un-suspend) playback where it left off.
  {"type": "barge_in"}                — barge-in confirmed; stop audio playback fully (close
                                         the context) and don't wait for "interrupted". Audio
                                         was already paused via "audio_pause" at onset.
  {"type": "user_transcript", "text"} — what the barge-in speech was transcribed to,
                                         auto-submitted as the next prompt.
  {"type": "partial_transcript", "text"} — live, still-updating transcript of the
                                         current dictation or hands-free/barge-in speech
                                         (see "dictation_frame" and "mic_frame").
  {"type": "dictation_result",   "text"} — final dictation transcript once the user
                                         releases the mic button.
  {"type": "no_match",    "message"}
  {"type": "error",       "message"}

Run with:
  uvicorn server:app --reload --port 8000
"""

from __future__ import annotations
import asyncio
import base64
import json
import logging
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File
from starlette.websockets import WebSocketState
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from orchestrator import parse_session
from agent_factory import create_agents, AgentConfig
from session import MultiAgentSession, TurnEvent
from tts import MODEL_META, get_model, default_voice, CLOUD_TTS_MODELS, OUTPUT_SAMPLE_RATE as TTS_OUTPUT_RATE
from tools import TOOLS
from vad import BargeInVAD, SAMPLE_RATE as VAD_SAMPLE_RATE
import speaker_id
import llm
from tracing import Trace

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

MAX_BARGE_IN_BUFFER_SEC = 8.0   # force-finalize a barge-in utterance if VAD never sees trailing silence
STT_EXECUTOR_TIMEOUT_SEC = 12.0   # cap on how long we WAIT for any single-worker-executor call
                                 # (speaker-embedding, transcription, dictation, the /transcribe REST
                                 # endpoint) before giving up on THAT call. These are individually
                                 # fast in isolation (sub-second to a few seconds measured), but a
                                 # real production hang was observed taking 100+ seconds on live mic
                                 # audio that couldn't be reproduced with synthetic test audio.
                                 # Every one of these calls shares ONE single-worker executor
                                 # (_whisper_executor) — Python can't force-kill a running thread, so
                                 # a call that times out here would normally leave that worker
                                 # permanently blocked on the hung task, silently wedging every
                                 # subsequent call (from every session) behind it forever, each
                                 # timing out in turn with no recovery short of a process restart —
                                 # this was observed live. _recycle_whisper_executor() is the actual
                                 # fix: on a timeout, the wedged executor is abandoned (its stuck
                                 # thread leaks, since it can't be killed) and a fresh one takes over
                                 # for all future submissions, so a hang costs one bad utterance, not
                                 # the rest of the process's life.
MIN_BARGE_IN_SPEECH_MS = 350    # confirmed-speech duration required before an in-flight turn is
                                 # actually interrupted — filters out brief blips (e.g. the mic
                                 # picking up the agent's own TTS onset) that VAD's own onset
                                 # detection alone doesn't rule out
MIN_BARGE_IN_SPEECH_MS_DURING_PLAYBACK = 600   # higher bar while TTS audio is actively playing —
                                 # this is the acoustic-echo window (the mic hearing the agent's
                                 # own voice off speakers, no headphones), where false speech-onset
                                 # is far more likely than while just "thinking" pre-audio. Not a
                                 # fix for echo itself (that needs real AEC), just a mitigation
                                 # that requires a longer sustained utterance to fire during it.
                                 # NOTE: this only delays the *full teardown* (cancel LLM, submit
                                 # new turn) — audible playback is paused at raw onset regardless,
                                 # well before this window elapses (see the audio_pause path).
BARGE_IN_PREROLL_MS = 400       # how much mic audio to retain *before* VAD confirms speech-onset.
                                 # Silero's VADIterator only returns "start" a couple frames INTO the
                                 # utterance (after speech probability crosses threshold), so the attack
                                 # of the first word is already gone by the time buffering would begin.
                                 # We keep a rolling ring of the most recent audio at ALL times and seed
                                 # the utterance buffer with it on "start", so the leading phonemes
                                 # survive to Whisper instead of being clipped. float32 @ 16kHz = 4
                                 # bytes/sample → 400ms ≈ 25600 bytes.
MIN_ENROLL_AUDIO_SEC = 2.0      # minimum utterance length (raw capture, pre-trim) required to
                                 # ENROLL the session voiceprint. Verification tolerates short
                                 # utterances (embed() fails open below speaker_id.MIN_EMBED_SEC),
                                 # but the print every later utterance is judged against deserves
                                 # a higher bar — a snap enrollment off a one-word utterance was
                                 # one of the ways the real user got locked out of their session.
DICTATION_PARTIAL_INTERVAL_SEC = 0.8   # min gap between rolling-buffer re-transcriptions
DICTATION_MIN_AUDIO_SEC = 0.3           # don't bother transcribing tiny buffers
MAX_DICTATION_BUFFER_SEC = 15.0         # auto-finalize if the mic is left open this long — an
                                         # unbounded, mostly-silent buffer makes Whisper hallucinate
                                         # repeated/looping text (e.g. "see that again, see that again")


# Whisper transcription is CPU-bound and can hold a worker for ~1s+. Running
# it on the default executor (shared with real-time VAD frame processing)
# lets a burst of transcriptions starve VAD — barge-in detection lags or
# gets missed entirely right when responsiveness matters most. A dedicated
# single-worker pool isolates the real-time control path from bursty STT
# compute, and its single worker naturally serializes transcriptions so
# partials can't pile up and thrash CPU either.
_whisper_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper")


def _recycle_whisper_executor() -> None:
    """Call after any STT_EXECUTOR_TIMEOUT_SEC timeout (see its docstring for why
    this is necessary, not optional): abandons the current single-worker executor
    — whose one thread is presumed permanently stuck on the call that just timed
    out — and swaps in a fresh one for every future submission. The old thread
    leaks (Python has no way to force-kill a running thread) but, once nothing is
    submitted to its pool anymore, it can no longer block anything else."""
    global _whisper_executor
    _whisper_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper")
    log.warning("[whisper_executor] recycled after a hung task; a stuck worker thread is now abandoned")


# Pre-roll ring byte budget: float32 (4 bytes) @ 16kHz. Trimmed to this on every mic frame.
BARGE_IN_PREROLL_BYTES = int(VAD_SAMPLE_RATE * 4 * BARGE_IN_PREROLL_MS / 1000)

# ── STT backend selection ────────────────────────────────────────────────────
# "whisper" (default): faster-whisper small.en, CPU (CTranslate2). ~1.2s for a
# 0.5s clip / ~2.6s for a 5s utterance on this M2, and more prone to short-clip
# hallucinations (guarded by the avg_logprob/no_speech gate + denylist), BUT it
# biases the DECODER toward the session vocab via `hotwords` — so distinctive
# terms like "Glidewell"/"BruxZir" are produced correctly at the source (2/2 on
# the user's REAL voice — the only validation that matters here; see
# "mlx-whisper" below). Truecased + punctuated.
# "mlx-whisper": the SAME small.en acoustic model, on the M2 GPU (Metal/MLX) —
# measured ~270ms warm vs faster-whisper's ~1.2-2.6s CPU, while keeping the exact
# biasing mechanism already proven on the user's voice (here via `initial_prompt`,
# Whisper's native context-conditioning — mechanically confirmed to recover
# "BruxZir" the same way `hotwords` does). This is the fast-local slot Parakeet
# (no biasing → 0/3 real) and sherpa-onnx zipformer (biasing, but a weaker
# acoustic model → failed live) both failed at; both were removed. IMPORTANT:
# only the user's live test on their real voice confirms this actually works —
# synthetic `say`-generated clips passed zipformer's same test and it still
# failed in real use, so a synthetic pass here is not sufficient evidence either.
# "deepgram": Deepgram Nova (cloud) — a pluggable industry-standard backend for
# benchmarking local vs. cloud. Streams to Deepgram's API with the session vocab
# as native keyword boosting. Needs DEEPGRAM_API_KEY; falls back to Whisper.
STT_BACKEND = os.getenv("STT_BACKEND", "whisper").strip().lower()
DEEPGRAM_MODEL = "nova-2"
MLX_WHISPER_MODEL = "mlx-community/whisper-small.en-mlx"

# On a failure we fall back to Whisper for that ONE utterance and cool down for
# _BACKEND_COOLDOWN_SEC before retrying — NOT a permanent disable. A transient
# failure (a network blip for Deepgram, a one-off decode error) permanently
# pinning the session to Whisper for its whole remaining lifetime (with only one
# easy-to-miss log line as evidence) was a real bug. A cooldown self-heals on the
# next utterance once it's passed, while still avoiding hammering a backend
# that's genuinely down (during an outage, each retry would otherwise cost up to
# Deepgram's 15s timeout on every single barge-in). A load-time failure (missing
# dep / failed model download) sets the cooldown to +inf — that won't self-heal.
_BACKEND_COOLDOWN_SEC = 30.0
_deepgram_cooldown_until = 0.0
_mlx_whisper_cooldown_until = 0.0

def _stt_backend_available(backend: str) -> bool:
    """Whether a backend is actually usable right now — surfaced via GET
    /stt_backends so the UI never offers an option that would just silently
    fall back (the same class of bug the stale hardcoded TTS model list had)."""
    if backend == "whisper":
        return True   # always installed; the universal fallback
    if backend == "mlx-whisper":
        return _mlx_whisper_cooldown_until != float("inf")   # False only after a proven load failure
    if backend == "deepgram":
        return bool(os.environ.get("DEEPGRAM_API_KEY", ""))
    return False

WHISPER_MODEL = "small.en"          # NOTE: switched off distil-small.en specifically to enable
                                     # the per-session vocabulary bias (see build_vocab_bias /
                                     # _transcribe_pcm_f32's `hotwords`). Distil-Whisper models
                                     # drop prompt/context conditioning during distillation, so
                                     # they IGNORE both `hotwords` and `initial_prompt` entirely
                                     # — verified here: distil-small.en gave identical output with
                                     # and without the bias, while small.en corrected "Bruxzer"→
                                     # "BruxZir", "Glidewell dental"→"Glidewell Dental", etc. The
                                     # standard small.en is ~464MB (vs 320MB) and a touch slower,
                                     # but it's the smallest model that actually honors the domain
                                     # bias this task is about. Same WhisperModel API, so the
                                     # confidence-based hallucination gate below is unaffected.
                                     # (Revert to "distil-small.en" if the biasing isn't wanted and
                                     # raw speed/size matters more than proper-noun accuracy.)

_whisper = None
_whisper_lock = threading.Lock()

def _get_whisper():
    global _whisper
    if _whisper is None:
        with _whisper_lock:
            if _whisper is None:
                from faster_whisper import WhisperModel
                log.info(f"Loading Whisper {WHISPER_MODEL}…")
                import time; t0 = time.perf_counter()
                _whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
                log.info(f"Whisper loaded in {(time.perf_counter()-t0)*1000:.0f}ms")
    return _whisper


def _warm_models():
    """Load all TTS models + Whisper in background threads so they're ready on first request."""
    def _load_tts(model_id: str):
        try:
            voice = default_voice(model_id)
            model = get_model(model_id)
            list(model.stream("Hello.", voice))
            log.info(f"[warmup] {model_id} ready")
        except Exception as e:
            log.warning(f"[warmup] {model_id} failed: {e}")

    def _load_stt():
        if STT_BACKEND == "mlx-whisper":
            try:
                # 60s, not STT_EXECUTOR_TIMEOUT_SEC (12s): MLX kernel compilation on
                # a genuinely cold start can itself take close to 10s, so the tight
                # per-utterance bound would false-positive here. .result(timeout=...)
                # raises concurrent.futures.TimeoutError (caught below by the broad
                # except) if this warmup call is truly stuck rather than just slow —
                # if warmup itself wedges the executor's one worker, EVERY real
                # request queues behind it before the server has served anything.
                _whisper_executor.submit(_transcribe_mlx_whisper,
                                          np.zeros(VAD_SAMPLE_RATE, dtype=np.float32), "").result(timeout=60.0)
                log.info("[warmup] mlx-whisper ready")
                return
            except Exception as e:
                _recycle_whisper_executor()
                # A WARMUP failure means the model/dep itself is broken (missing
                # mlx-whisper, failed weight download) — won't self-heal by
                # retrying in 30s, so disable for this process's lifetime.
                global _mlx_whisper_cooldown_until
                _mlx_whisper_cooldown_until = float("inf")
                log.warning(f"[warmup] mlx-whisper failed ({e}); falling back to Whisper")
        try:
            _get_whisper()
            log.info("[warmup] whisper ready")
        except Exception as e:
            log.warning(f"[warmup] whisper failed: {e}")

    def _load_vad():
        try:
            BargeInVAD()
            log.info("[warmup] silero-vad ready")
        except Exception as e:
            log.warning(f"[warmup] silero-vad failed: {e}")

    def _load_speaker_id():
        try:
            speaker_id.embed(np.zeros(speaker_id.SAMPLE_RATE, dtype=np.float32))
            log.info("[warmup] speaker-id ready")
        except Exception as e:
            log.warning(f"[warmup] speaker-id failed: {e}")

    def _load_llm():
        # Only the local backend has weights worth warming — "claude" is a
        # cloud call, same reasoning as skipping CLOUD_TTS_MODELS above.
        if llm.LLM_BACKEND != "local":
            return
        try:
            llm._get_local_model()
            log.info("[warmup] local LLM ready")
        except Exception as e:
            log.warning(f"[warmup] local LLM failed: {e}")

    for mid in MODEL_META:
        if mid in CLOUD_TTS_MODELS:
            continue   # cloud backend (Cartesia) — no local weights to warm, and warming = a paid call
        threading.Thread(target=_load_tts, args=(mid,), daemon=True, name=f"warmup-{mid}").start()
    threading.Thread(target=_load_stt, daemon=True, name="warmup-stt").start()
    threading.Thread(target=_load_vad, daemon=True, name="warmup-vad").start()
    threading.Thread(target=_load_speaker_id, daemon=True, name="warmup-speaker-id").start()
    threading.Thread(target=_load_llm, daemon=True, name="warmup-llm").start()


# Whisper's well-documented failure mode: fed a near-silent or noisy buffer,
# it can produce a short, fluent-sounding phrase that nobody actually said
# ("thank you", "you", "bye") instead of returning nothing. These specific
# phrases are also a case where Whisper's hallucinations tend to be
# deceptively CONFIDENT (they're extremely common in its training data —
# video outros etc. — so it produces them fluently even from near-silence),
# which is exactly why avg_logprob/no_speech_prob alone don't reliably catch
# them. But a real, clearly-spoken "thank you" must not get swallowed by
# this — so a denylist match only rejects when combined with a *softer*
# secondary confidence signal below, never as a standalone reject.
_HALLUCINATION_DENYLIST = {
    "thank you", "thanks for watching", "you", "bye", "so", "okay", "", ".",
}
_DENYLIST_NO_SPEECH_FLOOR = 0.3   # softer than the hard 0.6 reject above
_DENYLIST_LOGPROB_CEILING = -0.5  # softer than the hard -1.0 reject above


# Common words that get capitalized purely by sentence/list position and
# would otherwise pollute the domain-vocabulary bias with generic noise. Kept
# lowercase for O(1) membership checks against a stripped token.
_BIAS_STOPWORDS = {
    "you", "your", "the", "a", "an", "i", "we", "they", "he", "she", "it",
    "this", "that", "these", "those", "and", "or", "but", "if", "when", "help",
    "please", "hello", "hi", "thanks", "thank", "yes", "no", "ok", "okay",
    "as", "for", "with", "about", "here", "there", "what", "who", "how", "why",
    "our", "their", "his", "her", "its", "my", "me", "us", "them", "so",
    "you're", "you'll", "i'm", "let", "let's",
}
_BIAS_MAX_CHARS = 400   # keep well under Whisper's practical hotwords token budget


def build_vocab_bias(agents, extra_terms: list[str] | None = None) -> str:
    """Build a domain-vocabulary bias string for a session's ASR calls so the
    recognizer is steered toward context-specific proper nouns it would
    otherwise mis-transcribe (e.g. "Glidewell Dental").

    Two sources, merged in priority order:
      1. ``extra_terms`` — words the USER supplied (plus any Exa-discovered
         nouns, see _exa_vocab_terms). Placed FIRST so they survive the length
         cap and take precedence, and kept verbatim — they skip the
         capitalization/stopword filter since they were given explicitly, not
         scraped.
      2. Auto-extracted from each agent's name + persona — runs of Capitalized
         words (single or multi-word), minus position-only capitalizations
         (sentence starts like "You"/"Here", via a stopword filter).
    Deduped preserving order, capped to Whisper's practical prompt budget.
    Returns "" when nothing useful is found — callers then behave exactly as
    before (no bias)."""
    terms: list[str] = []
    seen: set[str] = set()

    def _add(phrase: str) -> None:
        phrase = " ".join(phrase.split())   # normalize internal whitespace
        key = phrase.lower()
        if phrase and key not in seen:
            seen.add(key)
            terms.append(phrase)

    for t in (extra_terms or []):
        _add(t)

    for agent in agents or []:
        blob = f"{getattr(agent, 'name', '')}. {getattr(agent, 'persona', '')}"
        # Runs of Capitalized words, allowing possessives and internal
        # connectors so multi-word proper nouns survive intact
        # (e.g. "Glidewell Dental", "BruxZir").
        for match in re.findall(r"[A-Z][A-Za-z0-9]*(?:['’]s|[\s&/-]+[A-Z][A-Za-z0-9]*)*", blob):
            phrase = " ".join(match.split())
            words = phrase.split()
            # A lone capitalized token is only kept if it isn't a common word
            # capitalized by position; multi-word phrases are almost always
            # genuine proper nouns, so keep those as-is.
            if len(words) == 1 and words[0].lower().rstrip("’'s") in _BIAS_STOPWORDS:
                continue
            _add(phrase)

    bias = ", ".join(terms)
    if len(bias) > _BIAS_MAX_CHARS:
        bias = bias[:_BIAS_MAX_CHARS].rsplit(", ", 1)[0]
    return bias


def _exa_vocab_terms(seed_terms: list[str]) -> list[str]:
    """Best-effort vocabulary enrichment: web-search the user's own vocab words
    (via Exa) and pull domain nouns/proper-nouns out of the results, so the ASR
    bias also covers terms the user didn't type but that surround their topic
    (e.g. typing "Glidewell veneers" surfaces "Vivaneer", "BruxZir", "zirconia").

    Fully optional and non-blocking to correctness: returns [] when there's no
    EXA_API_KEY / ANTHROPIC_API_KEY, no seed terms, or on any failure — the
    session just falls back to the user's typed terms + persona extraction. Runs
    once at session start (see start_session), off the event loop."""
    seed = ", ".join(t for t in seed_terms if t).strip()
    exa_key = os.environ.get("EXA_API_KEY", "")
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not seed or not exa_key or not anthropic_key:
        return []

    # 1. Exa search on the user's seed terms → concatenated result text.
    try:
        from tools import _http_post
        raw = _http_post(
            "https://api.exa.ai/search",
            {"query": seed, "numResults": 5, "contents": {"text": {"maxCharacters": 500}}},
            headers={"x-api-key": exa_key},
        )
        results = json.loads(raw).get("results", [])
        corpus = " ".join(f"{r.get('title', '')} {(r.get('text') or '')}" for r in results).strip()
    except Exception as e:
        log.warning(f"[vocab] Exa enrichment search failed: {e}")
        return []
    if not corpus:
        return []

    # 2. Haiku pulls the speech-relevant nouns/proper-nouns out of that text.
    try:
        from anthropic import Anthropic
        client = Anthropic(api_key=anthropic_key)
        resp = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=200,
            system=(
                "You extract vocabulary for a speech recognizer. From the provided web-search text "
                "about the user's topic, list the domain-specific proper nouns, brand and product "
                "names, and technical jargon a speech-to-text system should be biased toward. Only "
                "include terms that actually appear in the text. Return them as a single "
                "comma-separated line, nothing else. No more than 25 terms."
            ),
            messages=[{"role": "user", "content": f"Topic: {seed}\n\nText:\n{corpus[:2500]}"}],
        )
        line = resp.content[0].text.strip()
        found = [t.strip() for t in line.split(",") if t.strip()]
        log.info(f"[vocab] Exa+LLM enrichment for {seed!r} → {found}")
        return found
    except Exception as e:
        log.warning(f"[vocab] vocab-term extraction failed: {e}")
        return []


_VOCAB_MIN_TERM_LEN = 4   # a bias term shorter than this is too short/generic to safely
                          # boost (Deepgram decode-time) — see use site for the reproduced
                          # failure this guards against


def _transcribe_pcm_f32(pcm_bytes: bytes, hotwords: str = "", backend: str = "") -> str:
    """Transcribe raw float32 PCM (16kHz mono) buffered from the barge-in mic
    stream. Dispatches to ``backend`` (whisper/mlx-whisper/deepgram) — defaults
    to the process-wide STT_BACKEND when not given (e.g. the /transcribe REST
    endpoint, which has no per-session backend to read). Every WS call site
    passes session.stt_backend instead, so each session can pick its own backend
    independently and change it live (see "set_stt_backend"). ``hotwords`` is the
    per-session vocab bias (see build_vocab_bias) — fed to Whisper's ``hotwords``,
    mlx-whisper's ``initial_prompt``, and Deepgram's keyword boosting (all
    decode-time biasing). A mlx-whisper/Deepgram failure falls back to local
    Whisper. All backends reject likely hallucinations."""
    global _deepgram_cooldown_until, _mlx_whisper_cooldown_until
    backend = (backend or STT_BACKEND).strip().lower()
    audio = np.frombuffer(pcm_bytes, dtype=np.float32)
    if len(audio) < VAD_SAMPLE_RATE * 0.2:
        return ""   # too short to be a real utterance
    if backend == "deepgram" and time.monotonic() >= _deepgram_cooldown_until:
        try:
            return _transcribe_deepgram(audio, hotwords)
        except Exception as e:
            _deepgram_cooldown_until = time.monotonic() + _BACKEND_COOLDOWN_SEC
            log.warning(f"[deepgram] call failed ({e}); using Whisper for this utterance, "
                        f"retrying Deepgram in {_BACKEND_COOLDOWN_SEC:.0f}s")
    if backend == "mlx-whisper" and time.monotonic() >= _mlx_whisper_cooldown_until:
        try:
            return _transcribe_mlx_whisper(audio, hotwords)
        except Exception as e:
            _mlx_whisper_cooldown_until = time.monotonic() + _BACKEND_COOLDOWN_SEC
            log.warning(f"[mlx-whisper] call failed ({e}); using Whisper (CPU) for this utterance, "
                        f"retrying mlx-whisper in {_BACKEND_COOLDOWN_SEC:.0f}s")
    return _transcribe_whisper(audio, hotwords)


def _transcribe_deepgram(audio: np.ndarray, hotwords: str = "") -> str:
    """Deepgram Nova (cloud). Sends the buffered utterance as WAV with the session
    vocab as keyword boosting (server-side decode-time biasing). Rejects likely
    junk via Deepgram's confidence score + the shared denylist. Raises on any
    transport/auth error so the dispatcher can fall back to Whisper."""
    import io, wave, urllib.request, urllib.parse
    key = os.environ.get("DEEPGRAM_API_KEY", "")
    if not key:
        raise RuntimeError("DEEPGRAM_API_KEY not set")

    # float32 [-1,1] → 16-bit PCM WAV (what Deepgram's pre-recorded endpoint wants)
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(VAD_SAMPLE_RATE)
        w.writeframes(pcm16)

    params = [("model", DEEPGRAM_MODEL), ("language", "en"),
              ("smart_format", "true"), ("punctuate", "true")]
    # Keyword boosting: one &keywords=term:boost per bias term (boost 2 = moderate).
    # Short/generic terms are excluded — reproduced live: boosting the auto-
    # extracted "CE" (from an "online CE courses" persona) made Deepgram
    # transcribe an isolated "Products." utterance as "CE." outright, while the
    # exact same audio came back correct with every other bias term applied and
    # "CE" removed. A short, common-sounding term gets enough of a decode-time
    # probability boost to hijack unrelated audio that only vaguely rhymes with
    # it.
    for term in (t for t in hotwords.split(", ") if t) if hotwords else []:
        if len(term) < _VOCAB_MIN_TERM_LEN:
            continue
        params.append(("keywords", f"{term}:2"))
    url = "https://api.deepgram.com/v1/listen?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, data=buf.getvalue(), method="POST",
        headers={"Authorization": f"Token {key}", "Content-Type": "audio/wav"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        result = json.loads(resp.read().decode("utf-8", errors="replace"))

    alt = result["results"]["channels"][0]["alternatives"][0]
    text = alt.get("transcript", "").strip()
    conf = alt.get("confidence", 1.0)
    if not text:
        return ""
    if conf < 0.5:
        log.info(f"[deepgram] rejected (confidence={conf:.2f}): {text!r}")
        return ""
    if text.lower().strip(" .!?") in _HALLUCINATION_DENYLIST and conf < 0.8:
        log.info(f"[deepgram] rejected (denylist, confidence={conf:.2f}): {text!r}")
        return ""
    return text


def _transcribe_mlx_whisper(audio: np.ndarray, hotwords: str = "") -> str:
    """The same small.en Whisper acoustic model as _transcribe_whisper, on the M2
    GPU via MLX — measured ~270ms warm vs ~1.2-2.6s on the CPU path. No dedicated
    ``hotwords`` param in this runtime (that's CTranslate2-specific); biases via
    ``initial_prompt`` instead, Whisper's native context-conditioning — mechanically
    confirmed to recover an out-of-vocabulary term the same way hotwords does.
    Same gate as _transcribe_whisper (segment fields are identical: avg_logprob,
    no_speech_prob, compression_ratio)."""
    import mlx_whisper
    result = mlx_whisper.transcribe(
        audio, path_or_hf_repo=MLX_WHISPER_MODEL, language="en",
        condition_on_previous_text=False, initial_prompt=hotwords or None,
    )
    segments = result.get("segments", [])
    if not segments:
        return ""

    text = " ".join(s["text"].strip() for s in segments).strip()
    avg_no_speech = sum(s["no_speech_prob"] for s in segments) / len(segments)
    avg_logprob = sum(s["avg_logprob"] for s in segments) / len(segments)
    max_compression = max(s["compression_ratio"] for s in segments)

    if avg_no_speech > 0.6:
        log.info(f"[mlx-whisper] rejected (no_speech_prob={avg_no_speech:.2f}): {text!r}")
        return ""
    if avg_logprob < -1.0:
        log.info(f"[mlx-whisper] rejected (avg_logprob={avg_logprob:.2f}): {text!r}")
        return ""
    if max_compression > 2.4:
        log.info(f"[mlx-whisper] rejected (compression_ratio={max_compression:.2f}): {text!r}")
        return ""
    if text.lower().strip(" .!?") in _HALLUCINATION_DENYLIST:
        if avg_no_speech > _DENYLIST_NO_SPEECH_FLOOR or avg_logprob < _DENYLIST_LOGPROB_CEILING:
            log.info(f"[mlx-whisper] rejected (denylist, no_speech={avg_no_speech:.2f}, "
                      f"logprob={avg_logprob:.2f}): {text!r}")
            return ""
    return text


def _transcribe_whisper(audio: np.ndarray, hotwords: str = "") -> str:
    """faster-whisper path. Rejects likely hallucinations using segment-level
    confidence metadata (no_speech_prob, avg_logprob, compression_ratio) plus a
    denylist, rather than trusting every transcript Whisper hands back — a long,
    mostly-silent buffer can otherwise produce a confident phrase no one said."""
    model = _get_whisper()
    segments, _ = model.transcribe(
        audio, language="en", vad_filter=True, condition_on_previous_text=False,
        hotwords=hotwords or None,
    )
    segments = list(segments)
    if not segments:
        return ""

    text = " ".join(s.text.strip() for s in segments).strip()
    avg_no_speech = sum(s.no_speech_prob for s in segments) / len(segments)
    avg_logprob = sum(s.avg_logprob for s in segments) / len(segments)
    max_compression = max(s.compression_ratio for s in segments)

    if avg_no_speech > 0.6:
        log.info(f"[whisper] rejected (no_speech_prob={avg_no_speech:.2f}): {text!r}")
        return ""
    if avg_logprob < -1.0:
        log.info(f"[whisper] rejected (avg_logprob={avg_logprob:.2f}): {text!r}")
        return ""
    if max_compression > 2.4:
        log.info(f"[whisper] rejected (compression_ratio={max_compression:.2f}): {text!r}")
        return ""
    if text.lower().strip(" .!?") in _HALLUCINATION_DENYLIST:
        if avg_no_speech > _DENYLIST_NO_SPEECH_FLOOR or avg_logprob < _DENYLIST_LOGPROB_CEILING:
            log.info(f"[whisper] rejected (denylist, no_speech={avg_no_speech:.2f}, "
                      f"logprob={avg_logprob:.2f}): {text!r}")
            return ""
        # Confident despite being a short/common phrase — genuinely said, keep it.

    return text


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Warming up TTS models in background…")
    _warm_models()
    yield


app = FastAPI(title="Voice Agent Platform", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_sessions: dict[str, MultiAgentSession] = {}


class AgentDef(BaseModel):
    name: str
    persona: str


class StartRequest(BaseModel):
    # Direct path: caller supplies fully-specified agent definitions.
    # Orchestrator (LLM) path is removed — personas are always user-defined.
    agents: list[AgentDef]
    session_name: str = ""
    # Optional user-supplied ASR vocabulary — important words/proper nouns the
    # recognizer should be biased toward (comma/newline separated). Augments the
    # auto-extraction from personas, and seeds Exa enrichment. "" = auto only.
    vocab: str = ""
    # Optional per-session STT backend override ("whisper"/"deepgram").
    # "" = use the process-wide STT_BACKEND default (see GET /stt_backends for
    # what's actually available). Also changeable live via "set_stt_backend".
    stt_backend: str = ""
    # Same pattern as stt_backend, for the LLM ("local"/"claude"). "" = the
    # process-wide llm.LLM_BACKEND default. Also changeable live via
    # "set_llm_backend".
    llm_backend: str = ""


class StartResponse(BaseModel):
    session_id: str
    agents: list[dict]
    stt_backend: str
    llm_backend: str
    exa_vocab: list[str] = []   # Exa-discovered terms from session start — the client
                                 # never otherwise learns these, since only the merged
                                 # vocab_bias string (not this list) gets logged server-side


@app.get("/models")
async def list_models():
    return [
        {
            "model_id":    meta.model_id,
            "label":       meta.label,
            "size_mb":     meta.size_mb,
            "description": meta.description,
            "voices":      meta.voices,
        }
        for meta in MODEL_META.values()
    ]


@app.get("/llm_backends")
async def list_llm_backends():
    """Same reasoning as /stt_backends: report which LLM backends actually
    work right now (MLX present for "local", ANTHROPIC_API_KEY set for
    "claude") rather than a hardcoded list the UI could offer stale."""
    return [
        {"id": bid, "label": meta.label, "description": meta.description, "available": llm.is_available(bid)}
        for bid, meta in llm.LLM_BACKEND_META.items()
    ]


@app.get("/stt_backends")
async def list_stt_backends():
    """Which STT backends exist AND are actually usable right now (a real
    dependency/API-key check, not a hardcoded list — the earlier TTS model
    dropdown went stale for exactly this reason: a frontend copy that never
    matched what the backend could actually do)."""
    options = [
        ("whisper",     "Whisper (local, CPU)",  "faster-whisper small.en — hotword biasing, truecased + punctuated, ~1.2s"),
        ("mlx-whisper", "Whisper (local, GPU)",  "Same model on the M2 GPU (MLX) — ~270ms, same biasing via initial_prompt"),
        ("deepgram",    "Deepgram (cloud)",      "Cloud ASR with native keyword boosting. Needs DEEPGRAM_API_KEY."),
    ]
    return [
        {"id": bid, "label": label, "description": desc, "available": _stt_backend_available(bid)}
        for bid, label, desc in options
    ]


@app.get("/tools")
async def list_tools():
    """Tools every agent can call mid-turn (see tools.py) — global, not
    per-session, but exposed here so the dashboard can show what's enabled."""
    return [
        {"name": t.name, "description": t.description}
        for t in TOOLS
    ]


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    import tempfile, os, time
    data = await audio.read()
    suffix = os.path.splitext(audio.filename or "audio.webm")[1] or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        tmp_path = f.name
    try:
        t0 = time.perf_counter()

        def _run():
            model = _get_whisper()
            segments, _ = model.transcribe(tmp_path, language="en", vad_filter=True)
            return " ".join(s.text.strip() for s in segments).strip()

        # Off the event loop and off Whisper's own dedicated executor — a
        # direct call here previously blocked every other request (WS turns,
        # VAD frames, everything) for the full transcription duration. Bounded
        # by STT_EXECUTOR_TIMEOUT_SEC too — an unbounded await here would hang
        # this HTTP response forever if the shared executor is ever stuck (see
        # _recycle_whisper_executor).
        try:
            text = await asyncio.wait_for(
                asyncio.get_event_loop().run_in_executor(_whisper_executor, _run),
                timeout=STT_EXECUTOR_TIMEOUT_SEC,
            )
        except asyncio.TimeoutError:
            _recycle_whisper_executor()
            raise HTTPException(status_code=504, detail="Transcription timed out")
        elapsed = (time.perf_counter() - t0) * 1000
        log.info(f"Whisper transcribed in {elapsed:.0f}ms: {text!r}")
        return {"text": text, "latency_ms": round(elapsed, 1)}
    finally:
        os.unlink(tmp_path)


@app.post("/session/start", response_model=StartResponse)
async def start_session(req: StartRequest):
    if not req.agents:
        raise HTTPException(status_code=400, detail="At least one agent is required.")
    agent_defs = [{"name": a.name, "persona": a.persona} for a in req.agents]
    agents = create_agents(agent_defs)
    session_id = str(uuid.uuid4())[:8]
    session = MultiAgentSession(agents=agents)

    # "" -> the process-wide default; an explicit choice ("deepgram")
    # is honored as-is even if not currently available — _transcribe_pcm_f32's
    # own cooldown/fallback handles that gracefully per-utterance rather than
    # rejecting the choice here.
    session.stt_backend = (req.stt_backend or STT_BACKEND).strip().lower()
    session.llm_backend = (req.llm_backend or llm.LLM_BACKEND).strip().lower()

    # Resolve the ASR vocab bias ONCE here (network-bound: Exa + LLM), off the
    # event loop. Keep the user's typed terms and the Exa-discovered terms SPLIT
    # so a later live edit (set_vocab) can replace the user's part while keeping
    # what Exa found at start.
    session.user_vocab = [t.strip() for t in re.split(r"[,\n]", req.vocab) if t.strip()]
    if session.user_vocab:
        session.exa_vocab = await asyncio.get_event_loop().run_in_executor(
            None, _exa_vocab_terms, session.user_vocab
        )
    session.vocab_bias = build_vocab_bias(agents, extra_terms=session.user_vocab + session.exa_vocab)

    _sessions[session_id] = session
    log.info(f"Session {session_id}: {[(a.name, a.model_id) for a in agents]}, "
             f"stt_backend={session.stt_backend!r}, llm_backend={session.llm_backend!r}")
    if session.vocab_bias:
        log.info(f"[session {session_id}] ASR vocab bias: {session.vocab_bias!r}")
    return StartResponse(session_id=session_id, agents=[_agent_dict(a) for a in agents],
                          stt_backend=session.stt_backend, llm_backend=session.llm_backend,
                          exa_vocab=session.exa_vocab)


@app.websocket("/session/{session_id}/stream")
async def stream_session(websocket: WebSocket, session_id: str):
    await websocket.accept()

    session = _sessions.get(session_id)
    if not session:
        await websocket.send_json({"type": "error", "message": "Session not found"})
        await websocket.close()
        return

    loop = asyncio.get_event_loop()
    vad = BargeInVAD()
    dictation_vad = BargeInVAD()   # separate hysteresis state from the barge-in `vad` above

    # Domain-vocabulary bias for this session's ASR calls — resolved at
    # /session/start (user's words + Exa-discovered nouns + persona extraction;
    # see start_session / build_vocab_bias). Every transcribe call below reads
    # session.vocab_bias LIVE (not a captured copy), so a "set_vocab" message can
    # edit the keywords mid-session and take effect on the very next utterance.
    if not session.vocab_bias:
        session.vocab_bias = build_vocab_bias(session.agents)   # pre-existing session fallback
    if session.vocab_bias:
        log.info(f"[session {session_id}] ASR vocab bias: {session.vocab_bias!r}")

    # Turn lifecycle: each turn (routing + all agents' text/TTS) runs as its own
    # background task so this handler's receive loop stays free to read
    # "interrupt"/"mic_frame" messages *while* a turn is in flight. Without this,
    # barge-in (and even the old manual interrupt button) could only ever be
    # noticed after the current turn had already finished on its own.
    active_turn_task: asyncio.Task | None = None

    # Barge-in state for this connection.
    barge_in_pending = False   # True from the moment speech-onset is captured until its
                                 # transcript is submitted (or discarded), guards
                                 # against double-firing on rapid VAD events.
    barge_in_confirmed = False  # True once buffered audio crosses MIN_BARGE_IN_SPEECH_MS —
                                 # only then do we actually interrupt an in-flight turn. Without
                                 # this, brief noise/mic echo of the agent's own TTS onset was
                                 # enough to kill a real response before any audio played.
    barge_in_ducked = False     # True while client playback is *paused* on speech onset but the
                                 # barge-in hasn't been confirmed yet (onset-first audio stop). It
                                 # must always be undone — either escalated to a full stop when the
                                 # barge-in confirms, or resumed if the onset turns out to be a
                                 # false trigger (echo) / the turn ends on its own.
    buffering = False
    speech_buffer = bytearray()
    buffering_started_at = 0.0
    preroll_buffer = bytearray()   # rolling ring of the most recent ~BARGE_IN_PREROLL_MS of mic
                                    # audio, kept up to date on EVERY mic_frame regardless of
                                    # buffering state, so the utterance buffer can be seeded with
                                    # the audio leading up to VAD's "start" (see BARGE_IN_PREROLL_MS).
    barge_in_partial_inflight = False   # rolling live-transcript re-run, same pattern as dictation
    barge_in_last_partial_at = 0.0
    utt_seed_bytes = 0          # how many bytes of pre-roll ring seeded the current utterance
                                 # buffer at onset — pre-onset audio, which during playback is the
                                 # agent's own TTS (echo). Whisper gets it (leading phonemes);
                                 # the speaker embedding must NOT (identity contamination).
    utt_during_playback = False  # True if the current utterance's onset overlapped agent audio
                                  # (in-flight turn or the client still draining buffered TTS) —
                                  # such audio is echo-suspect and never used for enrollment.
    voice_embedding: np.ndarray | None = None   # session's enrolled voiceprint (see speaker_id.py) —
                                                  # set from the first genuine hands-free/barge-in
                                                  # utterance, then every later one is checked against it

    # Client-side playback estimate. The server streams TTS chunks far faster
    # than real time and gets no playback-progress feedback from the browser, so
    # a turn's task can be long done while the client still has SECONDS of queued
    # audio. Barge-in decisions must treat that tail as "playback in flight" —
    # this estimate (cumulative duration of float32@24kHz chunks sent, tracked
    # against the wall clock, with pause bookkeeping) is how the server knows.
    playback_until = 0.0             # est. monotonic ts when client-side playback drains
    playback_paused_remaining = -1.0   # >=0 while playback is suspended via "audio_pause":
                                        # seconds of queued audio frozen by the suspension

    def client_audio_active() -> bool:
        return playback_paused_remaining > 0 or time.monotonic() < playback_until

    async def send_audio_pause():
        nonlocal playback_paused_remaining
        if playback_paused_remaining < 0:
            playback_paused_remaining = max(0.0, playback_until - time.monotonic())
        await websocket.send_json({"type": "audio_pause"})

    async def send_audio_resume():
        nonlocal playback_until, playback_paused_remaining
        if playback_paused_remaining >= 0:
            playback_until = time.monotonic() + playback_paused_remaining
            playback_paused_remaining = -1.0
        await websocket.send_json({"type": "audio_resume"})

    async def send_barge_in():
        # The client fully tears down its audio context on "barge_in" — whatever
        # was queued (playing or paused) is gone.
        nonlocal playback_until, playback_paused_remaining
        playback_until = 0.0
        playback_paused_remaining = -1.0
        await websocket.send_json({"type": "barge_in"})

    async def _safe_send(payload: dict):
        # A background finalize task (see _finalize_barge_in) can still be
        # running Whisper/Parakeet/speaker-embedding work after the client has
        # disconnected — the socket closing doesn't cancel it. Sending on a
        # closed ASGI connection raises; that's an expected race here (the
        # connection died while we were mid-transcription), not a bug, so it's
        # swallowed rather than logged as an error and left to crash the
        # session's main receive loop.
        if websocket.client_state != WebSocketState.CONNECTED:
            return
        try:
            await websocket.send_json(payload)
        except Exception:
            pass

    # Rolling-buffer dictation state (manual mic button in PromptInput).
    dictation_active = False
    dictation_buffer = bytearray()
    dictation_partial_inflight = False
    dictation_last_partial_at = 0.0

    async def on_event(event: TurnEvent):
        nonlocal playback_until, playback_paused_remaining
        try:
            if event.kind == "routing":
                await websocket.send_json({
                    "type": "routing",
                    "agent_id":   event.agent.agent_id,
                    "agent_name": event.agent.name,
                    "reason":     event.routing_reason,
                })
            elif event.kind == "turn_start":
                await websocket.send_json({
                    "type": "turn_start",
                    "agent_id":   event.agent.agent_id,
                    "agent_name": event.agent.name,
                    "turn_id":    event.turn_id,
                })
            elif event.kind == "tool_call":
                await websocket.send_json({
                    "type":       "tool_call",
                    "agent_id":   event.agent.agent_id,
                    "agent_name": event.agent.name,
                    "tool_name":  event.text,
                })
            elif event.kind == "text_chunk":
                await websocket.send_json({
                    "type":       "text_chunk",
                    "agent_id":   event.agent.agent_id,
                    "agent_name": event.agent.name,
                    "text":       event.text,
                })
            elif event.kind == "turn_text":
                await websocket.send_json({
                    "type":       "turn_text",
                    "agent_id":   event.agent.agent_id,
                    "agent_name": event.agent.name,
                    "text":       event.text,
                    "latency_ms": event.latency_ms,
                    "tool_calls": event.tool_calls,
                })
            elif event.kind == "audio_chunk":
                # Advance the client-playback estimate by this chunk's duration
                # (raw float32 PCM @ TTS_OUTPUT_RATE — see tts.TTSModel.stream).
                # While playback is suspended the queued audio grows instead.
                chunk_sec = len(event.audio) / (4 * TTS_OUTPUT_RATE)
                if playback_paused_remaining >= 0:
                    playback_paused_remaining += chunk_sec
                else:
                    playback_until = max(playback_until, time.monotonic()) + chunk_sec
                await websocket.send_json({
                    "type":           "audio_chunk",
                    "agent_id":       event.agent.agent_id,
                    "agent_name":     event.agent.name,
                    "audio":          base64.b64encode(event.audio).decode(),
                    "text":           event.text,   # set only on the first audio piece of a new sentence
                    "ttfa_ms":        round(event.ttfa_ms, 1),
                    "model_load_ms":  round(event.model_load_ms, 1),
                    "turn_id":        event.turn_id,
                })
            elif event.kind == "audio_end":
                await websocket.send_json({
                    "type":     "audio_end",
                    "agent_id": event.agent.agent_id,
                    "trace":    event.trace,   # {} if this turn had no upstream trace
                })
            elif event.kind == "interrupted":
                await websocket.send_json({"type": "interrupted"})
            elif event.kind == "no_match":
                await websocket.send_json({"type": "no_match", "message": event.text})
        except Exception as e:
            log.error(f"WebSocket send error: {e}")

    async def start_turn(prompt_text: str, trace: Trace | None = None) -> asyncio.Task:
        """Start a new turn as a background task, first waiting (briefly) for
        any still-unwinding previous turn so two turns never run concurrently
        against the same session state. `trace` carries the mic/VAD/STT spans
        already recorded for this utterance (barge-in/hands-free path) so
        session.py's LLM/TTS spans land in the same trace; a typed "prompt"
        message has no upstream audio and passes None — handle_prompt starts
        a fresh trace of its own in that case."""
        nonlocal active_turn_task
        if active_turn_task is not None and not active_turn_task.done():
            session.interrupt()
            try:
                await asyncio.wait_for(active_turn_task, timeout=2.0)
            except asyncio.TimeoutError:
                log.warning(f"Session {session_id}: previous turn hadn't wound down after 2s, "
                            f"starting the next turn anyway")
            except Exception as e:
                log.error(f"Session {session_id}: previous turn raised during wind-down: {e}")
        active_turn_task = asyncio.create_task(session.handle_prompt(prompt_text, on_event, trace=trace))
        return active_turn_task

    async def handle_mic_frame(data: dict):
        nonlocal barge_in_pending, barge_in_confirmed, barge_in_ducked, buffering, speech_buffer, buffering_started_at, active_turn_task
        nonlocal barge_in_partial_inflight, barge_in_last_partial_at, preroll_buffer
        nonlocal voice_embedding, utt_seed_bytes, utt_during_playback
        audio_bytes = base64.b64decode(data.get("audio", ""))
        if not audio_bytes:
            return
        # Silero ONNX on a 32ms frame is sub-millisecond — call it inline rather
        # than paying a thread-hop, and so it never contends with Whisper for a
        # worker (see _whisper_executor).
        event = vad.process_bytes(audio_bytes)

        # VAD speech-start always begins capturing an utterance — whether that's
        # a genuine barge-in (a turn is still in flight: thinking or speaking) or
        # the user just starting their next turn hands-free after the agent has
        # gone quiet. The actual interrupt is deferred until MIN_BARGE_IN_SPEECH_MS
        # of buffered audio confirms this is real speech, not a brief blip (e.g.
        # mic echo of the agent's own TTS onset) — see MIN_BARGE_IN_SPEECH_MS.
        if event == "start" and not barge_in_pending:
            barge_in_pending = True
            barge_in_confirmed = False
            barge_in_ducked = False
            buffering = True
            # Seed with the pre-roll ring FIRST — this is the audio from the
            # ~BARGE_IN_PREROLL_MS leading up to detection (the first word's
            # attack, which VAD only confirmed a few frames late). preroll_buffer
            # does not yet include the current frame (the ring is updated below),
            # so appending audio_bytes right after won't double-count it.
            speech_buffer = bytearray(preroll_buffer)
            utt_seed_bytes = len(speech_buffer)
            buffering_started_at = time.monotonic()
            barge_in_partial_inflight = False
            barge_in_last_partial_at = 0.0
            # Echo-suspect if the agent could be audible right now: a turn is in
            # flight (thinking or streaming) OR the client is still draining
            # buffered TTS from an already-finished turn (client_audio_active —
            # the task being done says nothing about the speakers being quiet).
            utt_during_playback = (
                (active_turn_task is not None and not active_turn_task.done())
                or session.tts_active or client_audio_active()
            )

            # Onset-first audio stop: the instant VAD reports speech onset while
            # agent audio may be audible, pause client playback *before* confirming
            # this is a real barge-in. Confirmation (required_ms, below) still gates
            # the heavy teardown (cancel LLM, transcribe, submit new turn). Pausing
            # removes the agent's voice from the speakers immediately — which also
            # removes the echo source, so genuine user speech can then confirm
            # cleanly, while a pure echo blip just gets resumed.
            if utt_during_playback:
                barge_in_ducked = True
                log.info(f"⏸️  [session {session_id}] speech onset during playback — pausing audio (pending confirmation)")
                await send_audio_pause()

        # Keep the pre-roll ring current on EVERY frame, buffering or not, and
        # trim it to the byte budget so it never grows unbounded. Done after the
        # "start" seed above so the seed reflects audio strictly before this frame.
        preroll_buffer.extend(audio_bytes)
        if len(preroll_buffer) > BARGE_IN_PREROLL_BYTES:
            del preroll_buffer[:-BARGE_IN_PREROLL_BYTES]

        if buffering:
            speech_buffer.extend(audio_bytes)
            turn_in_flight = active_turn_task is not None and not active_turn_task.done()

            # We ducked playback expecting a barge-in, but the turn has since ended
            # on its own AND the client has no (estimated) audio left queued —
            # there's nothing left to interrupt or to keep silenced, undo the duck.
            # (If paused audio IS still queued, it stays paused until this
            # utterance's accept/reject decision at finalize — resuming it into
            # the user's face mid-utterance would just re-create the echo.)
            if barge_in_ducked and not turn_in_flight and not client_audio_active():
                barge_in_ducked = False
                await send_audio_resume()

            if not barge_in_confirmed:
                # Stream-time, not wall-clock: mic frames arrive in bursts (they
                # queue up behind the receive loop's inline transcription awaits,
                # then drain in milliseconds), so wall-clock "elapsed since onset"
                # can wildly under-read the captured speech. The buffered audio
                # itself (minus the pre-roll seed) IS the utterance duration.
                speech_ms = (len(speech_buffer) - utt_seed_bytes) / (VAD_SAMPLE_RATE * 4) * 1000
                audible = session.tts_active or client_audio_active()
                required_ms = MIN_BARGE_IN_SPEECH_MS_DURING_PLAYBACK if audible else MIN_BARGE_IN_SPEECH_MS
                supersedes = turn_in_flight or client_audio_active()   # something to interrupt/replace
                if supersedes and speech_ms >= required_ms:
                    barge_in_confirmed = True
                    if voice_embedding is None:
                        # No voiceprint enrolled yet — nothing to verify against, so
                        # cancel in-flight generation immediately (keeps barge-in snappy
                        # pre-enrollment, exactly the behavior before voice-lock).
                        barge_in_ducked = False   # escalated to a full stop; the client closes its audio context
                        session.interrupt()   # sets the stop_event: in-flight LLM stream + TTS loop unwind on their own
                        log.info(f"🔴 [session {session_id}] BARGE-IN confirmed — canceling in-flight generation")
                        await send_barge_in()
                    else:
                        # A voice is enrolled: the interrupt is DEFERRED until this
                        # utterance passes speaker verification at finalize — one
                        # decision point per utterance. A voice that turns out not to
                        # be the enrolled speaker must leave the in-flight turn fully
                        # intact (generation keeps running; playback stays paused via
                        # the onset duck and resumes on reject).
                        log.info(f"🟡 [session {session_id}] barge-in speech confirmed — holding interrupt for speaker verification")
                        if not barge_in_ducked:
                            barge_in_ducked = True
                            await send_audio_pause()
                elif not supersedes and speech_ms >= MIN_BARGE_IN_SPEECH_MS:
                    barge_in_confirmed = True
                    log.info(f"🎙️ [session {session_id}] speech detected — listening for the next turn")

            # Live rolling-buffer partial transcript — same re-transcribe-the-growing-
            # buffer approach as dictation, gated on barge_in_confirmed so we don't
            # burn Whisper cycles transcribing brief echo blips that never pan out.
            if barge_in_confirmed:
                now = time.monotonic()
                if not barge_in_partial_inflight and (now - barge_in_last_partial_at) >= DICTATION_PARTIAL_INTERVAL_SEC \
                        and len(speech_buffer) >= VAD_SAMPLE_RATE * 4 * DICTATION_MIN_AUDIO_SEC:
                    barge_in_partial_inflight = True
                    barge_in_last_partial_at = now
                    pcm_snapshot = bytes(speech_buffer)

                    async def _run_barge_in_partial():
                        nonlocal barge_in_partial_inflight
                        try:
                            text = await asyncio.wait_for(
                                loop.run_in_executor(_whisper_executor, _transcribe_pcm_f32, pcm_snapshot, session.vocab_bias, session.stt_backend),
                                timeout=STT_EXECUTOR_TIMEOUT_SEC,
                            )
                            if text.strip():
                                await _safe_send({"type": "partial_transcript", "text": text})
                        except asyncio.TimeoutError:
                            _recycle_whisper_executor()
                            log.warning(f"[session {session_id}] barge-in partial transcription timed out "
                                        f"after {STT_EXECUTOR_TIMEOUT_SEC:.0f}s, dropping this partial")
                        except Exception as e:
                            log.error(f"[session {session_id}] barge-in partial transcription error: {e}")
                        finally:
                            barge_in_partial_inflight = False

                    asyncio.create_task(_run_barge_in_partial())

            timed_out = (time.monotonic() - buffering_started_at) > MAX_BARGE_IN_BUFFER_SEC
            if event == "end" or timed_out:
                if timed_out:
                    log.info(f"[session {session_id}] barge-in speech buffer hit {MAX_BARGE_IN_BUFFER_SEC}s cap, finalizing")
                buffering = False
                pcm = bytes(speech_buffer)
                speech_buffer = bytearray()
                barge_in_pending = False

                if not barge_in_confirmed:
                    # Never crossed the confirmed-speech bar (short false trigger /
                    # echo blip): drop it without transcribing. No executor work
                    # involved, so this stays inline rather than backgrounded.
                    if barge_in_ducked:
                        barge_in_ducked = False
                        await send_audio_resume()
                    return

                # Speaker-embedding + transcription run on the single-worker
                # _whisper_executor and are usually fast, but a real hang was
                # observed taking 100+ seconds on live mic audio (see
                # STT_EXECUTOR_TIMEOUT_SEC). Backgrounding this instead of
                # awaiting it inline is the actual fix for that: handle_mic_frame
                # is awaited straight from the WS receive loop, so awaiting a
                # slow finalize here would freeze the ENTIRE session — no new
                # mic_frames processed, no "interrupt" message handled, nothing
                # — for however long that one call took. A backgrounded task lets
                # the receive loop stay responsive regardless of how long this runs.
                # Snapshot the onset timestamp now — buffering_started_at gets
                # reset on the very next utterance's "start" event, and this
                # finalize runs as a background task that could still be
                # pending when that happens.
                asyncio.create_task(_finalize_barge_in(pcm, utt_seed_bytes, utt_during_playback, buffering_started_at))

    async def _finalize_barge_in(pcm: bytes, seed_bytes: int, during_playback: bool, t_onset: float):
        nonlocal barge_in_ducked, voice_embedding, active_turn_task

        # One trace per utterance, anchored at VAD speech-onset (not "now") so
        # the mic/VAD span below reflects the full listen window rather than
        # starting at 0. Mic capture and VAD are one combined span here — the
        # frontend streams raw frames continuously and Silero just watches
        # them; there's no separately-timed "mic" stage distinct from VAD in
        # this architecture, so splitting them would be cosmetic, not honest.
        trace = Trace(t0=t_onset)
        trace.record("mic+vad", t_onset, time.monotonic())

        async def _resume_paused_playback():
            # The utterance produced no new turn — un-pause whatever the onset
            # duck silenced so the agent's audio doesn't stay suspended forever.
            nonlocal barge_in_ducked
            if barge_in_ducked:
                barge_in_ducked = False
                await send_audio_resume()

        pcm_f32 = np.frombuffer(pcm, dtype=np.float32)
        # Computed at most once per utterance and reused below for whichever of
        # "verify" / "enroll" / "refine" applies — all three need the same
        # embedding. embed() internally trims silence and returns None if what's
        # left is too short to be reliable (see speaker_id.MIN_EMBED_SEC).
        # The pre-roll seed is EXCLUDED here (Whisper still gets it below): it
        # is pre-onset audio, which during playback is the agent's own TTS off
        # the speakers — embedding it poisons the identity signal.
        embed_pcm = pcm_f32[seed_bytes // 4:]
        try:
            candidate = await asyncio.wait_for(
                loop.run_in_executor(_whisper_executor, speaker_id.embed, embed_pcm),
                timeout=STT_EXECUTOR_TIMEOUT_SEC,
            )
        except asyncio.TimeoutError:
            _recycle_whisper_executor()
            log.warning(f"[session {session_id}] speaker-embedding timed out "
                        f"after {STT_EXECUTOR_TIMEOUT_SEC:.0f}s, dropping this utterance")
            await _resume_paused_playback()
            return

        if voice_embedding is not None and not speaker_id.matches(voice_embedding, candidate):
            # THE single accept/reject decision for this utterance, made
            # BEFORE anything downstream runs. Rejected → no interrupt (the
            # confirm gate above deferred it), no Whisper, no router/LLM/TTS
            # — the in-flight turn is untouched and its paused playback
            # picks back up where the onset duck left it.
            log.info(f"[session {session_id}] speaker mismatch — ignoring utterance (not the enrolled voice)")
            await _safe_send({"type": "partial_transcript", "text": ""})   # clear any live partials it streamed
            await _resume_paused_playback()
            return

        try:
            with trace.span("stt", backend=session.stt_backend or "whisper"):
                transcript = await asyncio.wait_for(
                    loop.run_in_executor(_whisper_executor, _transcribe_pcm_f32, pcm, session.vocab_bias, session.stt_backend),
                    timeout=STT_EXECUTOR_TIMEOUT_SEC,
                )
        except asyncio.TimeoutError:
            _recycle_whisper_executor()
            log.warning(f"[session {session_id}] barge-in transcription timed out "
                        f"after {STT_EXECUTOR_TIMEOUT_SEC:.0f}s, dropping this utterance")
            await _resume_paused_playback()
            return

        if not transcript.strip():
            log.info(f"[session {session_id}] barge-in speech transcribed to nothing, ignoring")
            await _resume_paused_playback()
            return

        log.info(f"[session {session_id}] barge-in transcript: '{transcript}'")
        # Voiceprint bookkeeping — from CLEAN audio only. Enrolling (or
        # EMA-refining) off an utterance that overlapped agent playback bakes
        # TTS echo into the print, which can then lock the real user out of
        # their own session (observed: a barge-in-enrolled print rejecting
        # the very speaker who created it minutes later).
        if candidate is not None and not during_playback:
            if voice_embedding is None:
                if len(embed_pcm) >= VAD_SAMPLE_RATE * MIN_ENROLL_AUDIO_SEC:
                    # First genuine, clean, long-enough utterance — this is
                    # "you" from here on. Anything shorter/dirtier just tries
                    # again next time rather than locking in a bad print.
                    voice_embedding = candidate
                    log.info(f"[session {session_id}] voice enrolled — will only respond to this speaker for the rest of the session")
            else:
                # Confirmed match on a clean, reliable-length utterance — fold
                # it in so the print stays current instead of frozen on
                # whatever utterance it was enrolled from.
                voice_embedding = speaker_id.update(voice_embedding, candidate)

        await _safe_send({"type": "user_transcript", "text": transcript})

        # Accepted: this utterance replaces whatever the agent was doing.
        # If the interrupt was deferred pending verification (enrolled
        # path), or the old turn's task is already done but the client is
        # still draining its buffered audio (the task being done ≠ the
        # speakers being quiet), the stale playback is killed HERE — and
        # start_turn() then cancels + awaits the old generation — both
        # strictly BEFORE the new turn's router/LLM ever runs.
        if barge_in_ducked or client_audio_active():
            barge_in_ducked = False
            log.info(f"🔴 [session {session_id}] BARGE-IN confirmed — canceling in-flight generation")
            await send_barge_in()
        active_turn_task = await start_turn(transcript, trace=trace)

    async def finalize_dictation(reason: str):
        nonlocal dictation_active, dictation_buffer
        dictation_active = False
        pcm = bytes(dictation_buffer)
        dictation_buffer = bytearray()
        # Awaited directly from the WS receive loop (via handle_dictation_frame /
        # dictation_stop) — an unbounded hang here would freeze this session's
        # entire connection, not just dictation. Bounded + self-healing for the
        # same reason as the barge-in paths (see STT_EXECUTOR_TIMEOUT_SEC).
        try:
            text = await asyncio.wait_for(
                loop.run_in_executor(_whisper_executor, _transcribe_pcm_f32, pcm, session.vocab_bias, session.stt_backend),
                timeout=STT_EXECUTOR_TIMEOUT_SEC,
            )
        except asyncio.TimeoutError:
            _recycle_whisper_executor()
            log.warning(f"[session {session_id}] dictation transcription timed out "
                        f"after {STT_EXECUTOR_TIMEOUT_SEC:.0f}s, dropping this result")
            await _safe_send({"type": "dictation_result", "text": ""})
            return
        log.info(f"[session {session_id}] dictation result ({reason}): '{text}'")
        await _safe_send({"type": "dictation_result", "text": text})

    async def handle_dictation_frame(data: dict):
        nonlocal dictation_active, dictation_buffer, dictation_partial_inflight, dictation_last_partial_at
        audio_bytes = base64.b64decode(data.get("audio", ""))
        if not audio_bytes or not dictation_active:
            return
        dictation_buffer.extend(audio_bytes)

        vad_event = dictation_vad.process_bytes(audio_bytes)   # sub-ms, no executor needed
        if vad_event == "end":
            await finalize_dictation("VAD silence")
            return

        if len(dictation_buffer) >= VAD_SAMPLE_RATE * 4 * MAX_DICTATION_BUFFER_SEC:
            log.info(f"[session {session_id}] dictation buffer hit {MAX_DICTATION_BUFFER_SEC}s cap, auto-finalizing")
            await finalize_dictation("15s cap")
            return

        now = time.monotonic()
        if dictation_partial_inflight or (now - dictation_last_partial_at) < DICTATION_PARTIAL_INTERVAL_SEC:
            return
        if len(dictation_buffer) < VAD_SAMPLE_RATE * 4 * DICTATION_MIN_AUDIO_SEC:
            return

        dictation_partial_inflight = True
        dictation_last_partial_at = now
        pcm_snapshot = bytes(dictation_buffer)

        async def _run_partial():
            nonlocal dictation_partial_inflight
            try:
                text = await asyncio.wait_for(
                    loop.run_in_executor(_whisper_executor, _transcribe_pcm_f32, pcm_snapshot, session.vocab_bias, session.stt_backend),
                    timeout=STT_EXECUTOR_TIMEOUT_SEC,
                )
                if text.strip() and websocket.client_state == WebSocketState.CONNECTED:
                    await websocket.send_json({"type": "partial_transcript", "text": text})
            except asyncio.TimeoutError:
                _recycle_whisper_executor()
                log.warning(f"[session {session_id}] dictation partial transcription timed out "
                            f"after {STT_EXECUTOR_TIMEOUT_SEC:.0f}s, dropping this partial")
            except Exception as e:
                # Benign race: the client can disconnect while a partial transcription
                # from just before "dictation_stop" is still in flight.
                if websocket.client_state == WebSocketState.CONNECTED:
                    log.error(f"[session {session_id}] partial transcription error: {e}")
            finally:
                dictation_partial_inflight = False

        asyncio.create_task(_run_partial())

    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type")
            if msg_type == "prompt":
                prompt = data.get("text", "").strip()
                if prompt:
                    active_turn_task = await start_turn(prompt)
            elif msg_type == "mic_frame":
                await handle_mic_frame(data)
            elif msg_type == "dictation_start":
                dictation_active = True
                dictation_buffer = bytearray()
                dictation_partial_inflight = False
                dictation_last_partial_at = 0.0
                dictation_vad.reset()
            elif msg_type == "dictation_frame":
                await handle_dictation_frame(data)
            elif msg_type == "dictation_stop":
                await finalize_dictation("manual stop")
            elif msg_type == "set_voice":
                session.update_voice(data.get("agent_id", ""), data.get("voice", ""))
            elif msg_type == "set_model":
                session.update_model(data.get("agent_id", ""), data.get("model_id", ""))
            elif msg_type == "set_vocab":
                # Live keyword edit: replace the user's terms, keep the Exa-
                # discovered ones from session start, rebuild the bias. Instant
                # (no network) — effective on the next utterance since transcribe
                # reads session.vocab_bias live. Ack back so the UI can show what
                # is actually active (user terms + Exa + persona extraction).
                session.user_vocab = [t.strip() for t in re.split(r"[,\n]", data.get("vocab", "")) if t.strip()]
                session.vocab_bias = build_vocab_bias(
                    session.agents, extra_terms=session.user_vocab + session.exa_vocab
                )
                log.info(f"[session {session_id}] vocab updated live: {session.vocab_bias!r}")
                await websocket.send_json({
                    "type": "vocab_updated",
                    "vocab_bias": session.vocab_bias,
                    "exa_vocab": session.exa_vocab,   # unchanged by this edit, but the client
                                                       # never learned it in the first place — see StartResponse
                })
            elif msg_type == "set_stt_backend":
                # Live STT backend switch — session.stt_backend is read fresh on
                # every _transcribe_pcm_f32 call, so this takes effect starting
                # with the very next utterance. No restart, no other session
                # affected (each session picks its own backend independently).
                session.stt_backend = data.get("backend", session.stt_backend).strip().lower()
                log.info(f"[session {session_id}] STT backend changed to {session.stt_backend!r}")
                await websocket.send_json({"type": "stt_backend_updated", "backend": session.stt_backend})
            elif msg_type == "set_llm_backend":
                # Live LLM backend switch — session.llm_backend is read fresh on
                # every turn (see session.py's handle_prompt, passed through as
                # configurable["llm_backend"]), so this takes effect starting
                # with the very next prompt. No restart, no other session
                # affected.
                session.llm_backend = data.get("backend", session.llm_backend).strip().lower()
                log.info(f"[session {session_id}] LLM backend changed to {session.llm_backend!r}")
                await websocket.send_json({"type": "llm_backend_updated", "backend": session.llm_backend})
            elif msg_type == "interrupt":
                session.interrupt()
    except WebSocketDisconnect:
        log.info(f"Session {session_id} disconnected")
        session.interrupt()
        if active_turn_task is not None and not active_turn_task.done():
            try:
                await asyncio.wait_for(active_turn_task, timeout=2.0)
            except Exception:
                pass
    except Exception as e:
        log.error(f"Session {session_id} error: {e}")
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
    finally:
        _sessions.pop(session_id, None)


def _agent_dict(a: AgentConfig) -> dict:
    return {
        "agent_id":    a.agent_id,
        "name":        a.name,
        "persona":     a.persona,
        "voice_id":    a.voice_id,
        "voice_label": a.voice_label,
        "model_id":    a.model_id,
        "model_label": a.model_label,
        "model_size_mb": a.model_size_mb,
        "color":       a.color,
    }
