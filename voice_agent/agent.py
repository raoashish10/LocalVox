"""
LangGraph reasoning loop for the voice agent.

Graph:
  transcribe → reason → respond → synthesize
       ↑                               │
       └──────── (next turn) ──────────┘

The reasoning node uses Claude via the Anthropic API. The graph state carries
the full conversation history so the agent is multi-turn aware.
"""

import logging
import os
import time
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage

log = logging.getLogger(__name__)

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = "claude-haiku-4-5-20251001"   # low-latency model for voice


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class VoiceAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    transcript: str           # latest user utterance
    response_text: str        # agent's text response (before TTS)
    hop_latencies: dict       # {"stt_ms", "llm_ms", "tts_ms"} for the current turn


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def transcribe_node(state: VoiceAgentState) -> VoiceAgentState:
    """
    STT node: the transcript is already set before entering the graph
    (the pipeline runs Whisper outside the graph for cleaner latency tracking).
    This node formats it into a HumanMessage.
    """
    transcript = state["transcript"]
    return {
        "messages": [HumanMessage(content=transcript)],
    }


def reason_node(state: VoiceAgentState) -> VoiceAgentState:
    """
    LLM reasoning node: sends conversation history to Claude, gets response.
    Uses claude-haiku for minimal TTFT in a voice context.
    """
    if not ANTHROPIC_API_KEY:
        raise ValueError("ANTHROPIC_API_KEY not set")

    try:
        from anthropic import Anthropic
    except ImportError:
        raise ImportError("pip install anthropic")
    client = Anthropic(api_key=ANTHROPIC_API_KEY)
    messages = state["messages"]

    # Convert LangGraph messages to Anthropic format
    anthropic_msgs = []
    for m in messages:
        if isinstance(m, HumanMessage):
            anthropic_msgs.append({"role": "user", "content": m.content})
        elif isinstance(m, AIMessage):
            anthropic_msgs.append({"role": "assistant", "content": m.content})

    t0 = time.perf_counter()
    resp = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=256,
        system=(
            "You are a helpful voice assistant. Keep responses concise and natural "
            "for spoken conversation — 1-3 sentences max, no markdown, no lists."
        ),
        messages=anthropic_msgs,
    )
    llm_ms = (time.perf_counter() - t0) * 1000
    response_text = resp.content[0].text.strip()

    log.info(f"LLM ({CLAUDE_MODEL}): {llm_ms:.0f} ms  |  '{response_text[:60]}…'")

    hop_latencies = dict(state.get("hop_latencies") or {})
    hop_latencies["llm_ms"] = round(llm_ms, 2)

    return {
        "messages": [AIMessage(content=response_text)],
        "response_text": response_text,
        "hop_latencies": hop_latencies,
    }


def should_continue(state: VoiceAgentState) -> str:
    """Route: always go to END after synthesis (pipeline handles looping)."""
    return END


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_agent() -> StateGraph:
    builder = StateGraph(VoiceAgentState)
    builder.add_node("transcribe", transcribe_node)
    builder.add_node("reason", reason_node)

    builder.add_edge(START, "transcribe")
    builder.add_edge("transcribe", "reason")
    builder.add_edge("reason", END)

    return builder.compile()


AGENT = None   # lazy-initialized singleton


def get_agent():
    global AGENT
    if AGENT is None:
        AGENT = build_agent()
    return AGENT
