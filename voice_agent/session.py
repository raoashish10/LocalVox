"""
Multi-agent session: runs up to MAX_TURNS rounds of agent-to-agent conversation.

Each turn:
  1. Current agent generates a text response (LangGraph)
  2. TTS synthesizes it with the agent's unique Cartesia voice
  3. Audio chunks are streamed to the caller via an async callback
  4. The response is appended to the shared conversation thread
  5. Next agent takes a turn

The shared thread is a list of (agent_name, text) pairs converted to
HumanMessage/AIMessage from the perspective of whichever agent is speaking.
"""

from __future__ import annotations
import asyncio
import logging
import time
from dataclasses import dataclass
from typing import AsyncIterator, Callable, Awaitable

from langchain_core.messages import HumanMessage, AIMessage

from agent_factory import AgentConfig, create_agents
from agent import build_agent

log = logging.getLogger(__name__)

MAX_TURNS = 6


@dataclass
class TurnEvent:
    kind: str          # "turn_start" | "turn_text" | "audio_chunk" | "audio_end" | "session_end"
    agent: AgentConfig | None = None
    turn: int = 0
    text: str = ""
    audio: bytes = b""
    latency_ms: float = 0.0


# Callback type: receives TurnEvents as they happen
EventCallback = Callable[[TurnEvent], Awaitable[None]]


class MultiAgentSession:
    def __init__(self, agents: list[AgentConfig], topic: str):
        self.agents = agents
        self.topic = topic
        self._graphs = {a.agent_id: build_agent(a) for a in agents}
        self._thread: list[tuple[str, str]] = []   # (agent_name, text)

    def _build_messages(self, current_agent: AgentConfig) -> list:
        """
        Convert shared thread into messages from current agent's POV.
        Other agents' messages appear as HumanMessage; own messages as AIMessage.
        """
        msgs = []
        for speaker_name, text in self._thread:
            if speaker_name == current_agent.name:
                msgs.append(AIMessage(content=text))
            else:
                msgs.append(HumanMessage(content=f"{speaker_name}: {text}"))
        return msgs

    async def run(self, on_event: EventCallback):
        """Run up to MAX_TURNS turns, emitting TurnEvents via on_event."""
        # Seed the conversation with the topic as a HumanMessage from "User"
        self._thread.append(("User", f"Discuss the following topic: {self.topic}"))

        for turn_idx in range(MAX_TURNS):
            agent = self.agents[turn_idx % len(self.agents)]
            graph = self._graphs[agent.agent_id]

            await on_event(TurnEvent(kind="turn_start", agent=agent, turn=turn_idx + 1))

            # ── LLM ──────────────────────────────────────────────────────────
            messages = self._build_messages(agent)
            state = graph.invoke({
                "messages": messages,
                "response_text": "",
                "latency_ms": 0.0,
            })
            text = state["response_text"]
            llm_ms = state["latency_ms"]
            self._thread.append((agent.name, text))

            await on_event(TurnEvent(
                kind="turn_text", agent=agent, turn=turn_idx + 1,
                text=text, latency_ms=llm_ms,
            ))

            # ── TTS ───────────────────────────────────────────────────────────
            await _synthesize_and_emit(agent, text, turn_idx + 1, on_event)

        await on_event(TurnEvent(kind="session_end"))


async def _synthesize_and_emit(agent: AgentConfig, text: str,
                                turn: int, on_event: EventCallback):
    """Synthesize TTS for one agent turn and stream audio chunks via callback."""
    from tts import CartesiaTTS
    tts = CartesiaTTS(voice_id=agent.voice_id)

    loop = asyncio.get_event_loop()

    def _synth():
        return tts.synthesize(text)

    result = await loop.run_in_executor(None, _synth)

    # Emit audio in ~4KB chunks so the browser can start playing quickly
    chunk_size = 4096
    audio = result.audio_bytes
    for i in range(0, len(audio), chunk_size):
        await on_event(TurnEvent(
            kind="audio_chunk",
            agent=agent,
            turn=turn,
            audio=audio[i:i + chunk_size],
            latency_ms=result.latency.ttfa_ms if i == 0 else 0,
        ))

    await on_event(TurnEvent(kind="audio_end", agent=agent, turn=turn))
