"""
FastAPI server.

REST:
  GET  /models                   — list available TTS models + voices
  POST /session/start            — parse agent definitions, return session spec
  WS   /session/{id}/stream      — bidirectional event stream

Client → server (WS JSON):
  {"type": "prompt",    "text": "..."}
  {"type": "set_voice", "agent_id": "...", "voice": "..."}
  {"type": "set_model", "agent_id": "...", "model_id": "..."}
  {"type": "interrupt"}
  {"type": "mic_frame", "audio": "..."(b64 float32 PCM, 16kHz mono)}
    — continuous mic stream for barge-in VAD; sent whenever the client's
      mic monitoring is active (see dashboard). Harmless to send at any
      session state; the server only acts on it while TTS is playing.

Server → client (WS JSON):
  {"type": "routing",     "agent_id", "agent_name", "reason"}
  {"type": "turn_start",  "agent_id", "agent_name"}
  {"type": "turn_text",   "agent_id", "agent_name", "text", "latency_ms", "tool_calls"}
  {"type": "audio_chunk", "agent_id", "audio"(b64), "ttfa_ms", "model_load_ms"}
  {"type": "audio_end",   "agent_id"}
  {"type": "interrupted"}
  {"type": "barge_in"}                — user started speaking during TTS playback;
                                         stop audio playback immediately, don't wait
                                         for "interrupted".
  {"type": "user_transcript", "text"} — what the barge-in speech was transcribed to,
                                         auto-submitted as the next prompt.
  {"type": "no_match",    "message"}
  {"type": "error",       "message"}

Run with:
  uvicorn server:app --reload --port 8000
"""

from __future__ import annotations
import asyncio
import base64
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from orchestrator import parse_session
from agent_factory import create_agents, AgentConfig
from session import MultiAgentSession, TurnEvent
from tts import MODEL_META, get_model, default_voice
from vad import BargeInVAD, SAMPLE_RATE as VAD_SAMPLE_RATE

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

MAX_BARGE_IN_BUFFER_SEC = 8.0   # force-finalize a barge-in utterance if VAD never sees trailing silence


_whisper = None
_whisper_lock = threading.Lock()

def _get_whisper():
    global _whisper
    if _whisper is None:
        with _whisper_lock:
            if _whisper is None:
                from faster_whisper import WhisperModel
                log.info("Loading Whisper base.en…")
                import time; t0 = time.perf_counter()
                _whisper = WhisperModel("base.en", device="cpu", compute_type="int8")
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

    def _load_whisper():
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

    for mid in MODEL_META:
        threading.Thread(target=_load_tts, args=(mid,), daemon=True, name=f"warmup-{mid}").start()
    threading.Thread(target=_load_whisper, daemon=True, name="warmup-whisper").start()
    threading.Thread(target=_load_vad, daemon=True, name="warmup-vad").start()


def _transcribe_pcm_f32(pcm_bytes: bytes) -> str:
    """Transcribe raw float32 PCM (16kHz mono) buffered from the barge-in
    mic stream. Same Whisper model as /transcribe, just fed an in-memory
    array instead of an uploaded file."""
    audio = np.frombuffer(pcm_bytes, dtype=np.float32)
    if len(audio) < VAD_SAMPLE_RATE * 0.2:
        return ""   # too short to be a real utterance
    model = _get_whisper()
    segments, _ = model.transcribe(audio, language="en", vad_filter=True)
    return " ".join(s.text.strip() for s in segments).strip()


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Warming up TTS models in background…")
    _warm_models()
    yield


app = FastAPI(title="Voice Agent Platform", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_sessions: dict[str, MultiAgentSession] = {}


class StartRequest(BaseModel):
    text: str


class StartResponse(BaseModel):
    session_id: str
    agents: list[dict]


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
        model = _get_whisper()
        segments, _ = model.transcribe(tmp_path, language="en", vad_filter=True)
        text = " ".join(s.text.strip() for s in segments).strip()
        elapsed = (time.perf_counter() - t0) * 1000
        log.info(f"Whisper transcribed in {elapsed:.0f}ms: {text!r}")
        return {"text": text, "latency_ms": round(elapsed, 1)}
    finally:
        os.unlink(tmp_path)


@app.post("/session/start", response_model=StartResponse)
async def start_session(req: StartRequest):
    try:
        spec = parse_session(req.text)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    agents = create_agents(spec["agents"])
    session_id = str(uuid.uuid4())[:8]
    _sessions[session_id] = MultiAgentSession(agents=agents)

    log.info(f"Session {session_id}: {[(a.name, a.model_id) for a in agents]}")
    return StartResponse(session_id=session_id, agents=[_agent_dict(a) for a in agents])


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

    # Turn lifecycle: each turn (routing + all agents' text/TTS) runs as its own
    # background task so this handler's receive loop stays free to read
    # "interrupt"/"mic_frame" messages *while* a turn is in flight. Without this,
    # barge-in (and even the old manual interrupt button) could only ever be
    # noticed after the current turn had already finished on its own.
    active_turn_task: asyncio.Task | None = None

    # Barge-in state for this connection.
    barge_in_pending = False   # True from the moment a barge-in fires until its
                                 # transcript is submitted (or discarded), guards
                                 # against double-firing on rapid VAD events.
    buffering = False
    speech_buffer = bytearray()
    buffering_started_at = 0.0

    async def on_event(event: TurnEvent):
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
                await websocket.send_json({
                    "type":           "audio_chunk",
                    "agent_id":       event.agent.agent_id,
                    "audio":          base64.b64encode(event.audio).decode(),
                    "ttfa_ms":        round(event.ttfa_ms, 1),
                    "model_load_ms":  round(event.model_load_ms, 1),
                })
            elif event.kind == "audio_end":
                await websocket.send_json({
                    "type":     "audio_end",
                    "agent_id": event.agent.agent_id,
                })
            elif event.kind == "interrupted":
                await websocket.send_json({"type": "interrupted"})
            elif event.kind == "no_match":
                await websocket.send_json({"type": "no_match", "message": event.text})
        except Exception as e:
            log.error(f"WebSocket send error: {e}")

    async def start_turn(prompt_text: str) -> asyncio.Task:
        """Start a new turn as a background task, first waiting (briefly) for
        any still-unwinding previous turn so two turns never run concurrently
        against the same session state."""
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
        active_turn_task = asyncio.create_task(session.handle_prompt(prompt_text, on_event))
        return active_turn_task

    async def handle_mic_frame(data: dict):
        nonlocal barge_in_pending, buffering, speech_buffer, buffering_started_at, active_turn_task
        audio_bytes = base64.b64decode(data.get("audio", ""))
        if not audio_bytes:
            return
        event = await loop.run_in_executor(None, vad.process_bytes, audio_bytes)

        if event == "start" and session.tts_active and not barge_in_pending:
            barge_in_pending = True
            buffering = True
            speech_buffer = bytearray()
            buffering_started_at = time.monotonic()
            session.interrupt()   # sets the stop_event: in-flight LLM stream + TTS loop unwind on their own
            log.info(f"🔴 [session {session_id}] BARGE-IN detected — stopping playback, canceling in-flight generation")
            await websocket.send_json({"type": "barge_in"})

        if buffering:
            speech_buffer.extend(audio_bytes)
            timed_out = (time.monotonic() - buffering_started_at) > MAX_BARGE_IN_BUFFER_SEC
            if event == "end" or timed_out:
                if timed_out:
                    log.info(f"[session {session_id}] barge-in speech buffer hit {MAX_BARGE_IN_BUFFER_SEC}s cap, finalizing")
                buffering = False
                pcm = bytes(speech_buffer)
                speech_buffer = bytearray()
                transcript = await loop.run_in_executor(None, _transcribe_pcm_f32, pcm)
                barge_in_pending = False
                if transcript.strip():
                    log.info(f"[session {session_id}] barge-in transcript: '{transcript}'")
                    await websocket.send_json({"type": "user_transcript", "text": transcript})
                    active_turn_task = await start_turn(transcript)
                else:
                    log.info(f"[session {session_id}] barge-in speech transcribed to nothing, ignoring")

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
            elif msg_type == "set_voice":
                session.update_voice(data.get("agent_id", ""), data.get("voice", ""))
            elif msg_type == "set_model":
                session.update_model(data.get("agent_id", ""), data.get("model_id", ""))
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
