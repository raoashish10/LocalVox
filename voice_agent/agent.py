"""
Config-driven LangGraph reasoning node for a single voice agent.

Each agent instance is constructed with an AgentConfig and maintains
its own conversation state. Shared memory context is injected per-invoke
so all agents build on the same accumulated facts.
"""

import logging
import os
import time
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages

from agent_factory import AgentConfig

log = logging.getLogger(__name__)

CLAUDE_MODEL = "claude-haiku-4-5-20251001"


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    memory_context: str   # injected shared memory block
    response_text: str
    latency_ms: float


def build_agent(config: AgentConfig):
    """Build a compiled LangGraph for one agent with the given persona."""

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY not set")

    def reason_node(state: AgentState) -> AgentState:
        from anthropic import Anthropic
        client = Anthropic(api_key=api_key)

        anthropic_msgs = []
        for m in state["messages"]:
            if isinstance(m, HumanMessage):
                anthropic_msgs.append({"role": "user", "content": m.content})
            elif isinstance(m, AIMessage):
                anthropic_msgs.append({"role": "assistant", "content": m.content})

        memory_block = state.get("memory_context", "")
        system = (
            config.persona
            + memory_block
            + "\n\nIMPORTANT: You are speaking aloud. Never use markdown, bullet points, "
            "asterisks, headers, or lists. Speak in natural, flowing sentences only. "
            "Keep responses to 1 sentence max. Be direct, punchy, no filler phrases."
        )

        t0 = time.perf_counter()
        resp = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=100,
            system=system,
            messages=anthropic_msgs,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        text = resp.content[0].text.strip()
        log.info(f"[{config.name}] LLM {latency_ms:.0f}ms: '{text[:60]}…'")

        return {
            "messages": [AIMessage(content=text)],
            "response_text": text,
            "latency_ms": round(latency_ms, 2),
        }

    builder = StateGraph(AgentState)
    builder.add_node("reason", reason_node)
    builder.add_edge(START, "reason")
    builder.add_edge("reason", END)
    return builder.compile()
