"""
FastAPI server exposing:
  POST /session/start  — parse user text, spin up agents, return session spec
  WS   /session/{id}/stream — stream TurnEvents as JSON + binary audio

Run with:
  uvicorn server:app --reload --port 8000
"""

from __future__ import annotations
import asyncio
import base64
import json
import logging
import uuid
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from orchestrator import parse_session
from agent_factory import create_agents, AgentConfig
from session import MultiAgentSession, TurnEvent

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

app = FastAPI(title="Voice Agent Platform")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store: session_id → MultiAgentSession
_sessions: dict[str, MultiAgentSession] = {}
_session_specs: dict[str, dict] = {}


class StartRequest(BaseModel):
    text: str   # free-form user input describing the agents + topic


class StartResponse(BaseModel):
    session_id: str
    agents: list[dict]
    topic: str


@app.post("/session/start", response_model=StartResponse)
async def start_session(req: StartRequest):
    """Parse user intent and create a session. Returns session spec for the UI."""
    try:
        spec = parse_session(req.text)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    agents = create_agents(spec["agents"])
    session_id = str(uuid.uuid4())[:8]
    session = MultiAgentSession(agents=agents, topic=spec["topic"])
    _sessions[session_id] = session
    _session_specs[session_id] = spec

    log.info(f"Session {session_id} created: {[a.name for a in agents]} on '{spec['topic']}'")

    return StartResponse(
        session_id=session_id,
        agents=[_agent_dict(a) for a in agents],
        topic=spec["topic"],
    )


@app.websocket("/session/{session_id}/stream")
async def stream_session(websocket: WebSocket, session_id: str):
    """
    Stream TurnEvents to the frontend over WebSocket.
    Text events → JSON messages
    Audio chunks → JSON with base64-encoded audio data
    """
    await websocket.accept()

    session = _sessions.get(session_id)
    if not session:
        await websocket.send_json({"type": "error", "message": "Session not found"})
        await websocket.close()
        return

    async def on_event(event: TurnEvent):
        try:
            if event.kind == "turn_start":
                await websocket.send_json({
                    "type": "turn_start",
                    "agent_id": event.agent.agent_id,
                    "agent_name": event.agent.name,
                    "turn": event.turn,
                })

            elif event.kind == "turn_text":
                await websocket.send_json({
                    "type": "turn_text",
                    "agent_id": event.agent.agent_id,
                    "agent_name": event.agent.name,
                    "turn": event.turn,
                    "text": event.text,
                    "latency_ms": event.latency_ms,
                })

            elif event.kind == "audio_chunk":
                await websocket.send_json({
                    "type": "audio_chunk",
                    "agent_id": event.agent.agent_id,
                    "turn": event.turn,
                    "audio": base64.b64encode(event.audio).decode(),
                    "ttfa_ms": event.latency_ms,
                })

            elif event.kind == "audio_end":
                await websocket.send_json({
                    "type": "audio_end",
                    "agent_id": event.agent.agent_id,
                    "turn": event.turn,
                })

            elif event.kind == "session_end":
                await websocket.send_json({"type": "session_end"})

        except Exception as e:
            log.error(f"WebSocket send error: {e}")

    try:
        await session.run(on_event)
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
        _session_specs.pop(session_id, None)
        try:
            await websocket.close()
        except Exception:
            pass


def _agent_dict(a: AgentConfig) -> dict:
    return {
        "agent_id": a.agent_id,
        "name": a.name,
        "persona": a.persona,
        "voice_id": a.voice_id,
        "voice_label": a.voice_label,
        "color": a.color,
    }
