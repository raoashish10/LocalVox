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

Server → client (WS JSON):
  {"type": "routing",     "agent_id", "agent_name", "reason"}
  {"type": "turn_start",  "agent_id", "agent_name"}
  {"type": "turn_text",   "agent_id", "agent_name", "text", "latency_ms"}
  {"type": "audio_chunk", "agent_id", "audio"(b64), "ttfa_ms", "model_load_ms"}
  {"type": "audio_end",   "agent_id"}
  {"type": "interrupted"}
  {"type": "no_match",    "message"}
  {"type": "error",       "message"}

Run with:
  uvicorn server:app --reload --port 8000
"""

from __future__ import annotations
import asyncio
import base64
import logging
import uuid

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from orchestrator import parse_session
from agent_factory import create_agents, AgentConfig
from session import MultiAgentSession, TurnEvent
from tts import MODEL_META

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

app = FastAPI(title="Voice Agent Platform")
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

    try:
        while True:
            data = await websocket.receive_json()
            if data.get("type") == "prompt":
                prompt = data.get("text", "").strip()
                if prompt:
                    await session.handle_prompt(prompt, on_event)
            elif data.get("type") == "set_voice":
                session.update_voice(data.get("agent_id", ""), data.get("voice", ""))
            elif data.get("type") == "set_model":
                session.update_model(data.get("agent_id", ""), data.get("model_id", ""))
            elif data.get("type") == "interrupt":
                session.interrupt()
    except WebSocketDisconnect:
        log.info(f"Session {session_id} disconnected")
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
