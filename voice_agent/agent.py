"""
Config-driven LangGraph reasoning node for a single voice agent.

Each agent instance is constructed with an AgentConfig and maintains
its own conversation state. Shared memory context is injected per-invoke
so all agents build on the same accumulated facts.

Tool calling: the model can call web_search / get_current_datetime /
calculator mid-turn (see tools.py). This is the standard
LangGraph tool-calling
shape — call_model -> conditional edge -> tools -> back to call_model —
built against the raw Anthropic SDK (tool schemas converted from
LangChain @tool functions) rather than the langchain_anthropic chat
model wrapper, to avoid pulling in an extra dependency this close to a
demo.

Cancellation: call_model streams the response instead of using a single
blocking create() call, and checks state["cancel_event"] between stream
events. If it's set (barge-in fired mid-generation), the stream is closed
immediately and the node returns a "canceled" result instead of text —
this is what lets a barge-in actually tear down the in-flight Anthropic
request instead of just ignoring its result once it eventually finishes.

Sentence-chunked streaming: call_model also splits the streaming text into
complete sentences as they arrive (see _split_sentences) and fires
state["on_text_chunk"] for each one, instead of only exposing the full
response once generation finishes. session.py uses this to start
synthesizing + playing TTS audio for sentence 1 while the model is still
generating sentence 2 — the whole point being that perceived latency is
"time to first audio", not "time to full response".
"""

import logging
import os
import re
import threading
import time
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages

from agent_factory import AgentConfig
from tools import TOOLS_BY_NAME, ANTHROPIC_TOOL_SCHEMAS

log = logging.getLogger(__name__)

CLAUDE_MODEL = "claude-haiku-4-5-20251001"
MAX_TOOL_HOPS = 2   # bounds the call_model <-> tools loop for one turn


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    memory_context: str    # injected shared memory block
    response_text: str
    latency_ms: float       # total LLM time this turn (all hops)
    tool_latency_ms: float  # portion of latency_ms spent executing tools
    tool_calls: list[str]   # tool names invoked this turn, for logging/UI
    tool_hops: int           # call_model<->tools round trips *this turn* (bounds the loop)
    canceled: bool           # True if a barge-in interrupted generation
    cancel_event: object     # threading.Event | None, checked for barge-in
    on_tool_start: object    # Callable[[str], None] | None — fired the instant a tool
                              # starts executing, so the frontend can show live status
                              # instead of learning about tool use only after the turn ends
    on_text_chunk: object    # Callable[[str], None] | None — fired once per complete
                              # sentence as the model streams it, so TTS can start on
                              # sentence 1 before sentence 2 has even been generated


_SENTENCE_BOUNDARY = re.compile(r'(?<!\d)[.!?]\s+')


def _split_sentences(buffer: str) -> tuple[list[str], str]:
    """Split a growing text buffer into complete sentences plus a leftover
    remainder. Only matches punctuation already followed by whitespace in the
    buffer — never at the buffer's current end, since more text may still be
    streaming in — so the caller must do one final flush of the remainder
    once the stream actually ends. Skips periods preceded by a digit so
    decimals (e.g. "2.5") don't get split mid-number."""
    chunks = []
    start = 0
    for m in _SENTENCE_BOUNDARY.finditer(buffer):
        end = m.end()
        chunk = buffer[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
    return chunks, buffer[start:]


def _clean_content_block(block) -> dict:
    """Anthropic response content blocks (TextBlock/ToolUseBlock) carry
    response-only fields (e.g. "parsed_output") that .model_dump() includes
    but the messages input schema rejects. Round-tripping a block straight
    back into the next request's "messages" then 400s with something like
    "messages.N.content.0.text.parsed_output: Extra inputs are not
    permitted" — so keep only the fields the input schema actually accepts."""
    if block.type == "text":
        return {"type": "text", "text": block.text}
    if block.type == "tool_use":
        return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
    return block.model_dump()


def _to_anthropic_messages(messages: list[BaseMessage]) -> list[dict]:
    out = []
    for m in messages:
        if isinstance(m, HumanMessage):
            out.append({"role": "user", "content": m.content})
        elif isinstance(m, AIMessage):
            out.append({"role": "assistant", "content": m.content})
    return out


def build_agent(config: AgentConfig):
    """Build a compiled LangGraph for one agent with the given persona."""

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY not set")

    def call_model(state: AgentState) -> dict:
        from anthropic import Anthropic
        client = Anthropic(api_key=api_key)

        cancel_event: threading.Event | None = state.get("cancel_event")
        if cancel_event is not None and cancel_event.is_set():
            log.info(f"[{config.name}] skipping LLM call — already canceled")
            return {"canceled": True}

        on_text_chunk = state.get("on_text_chunk")

        def _emit_chunk(chunk: str):
            if chunk and on_text_chunk is not None:
                try:
                    on_text_chunk(chunk)
                except Exception as e:
                    log.warning(f"[{config.name}] on_text_chunk hook failed: {e}")

        memory_block = state.get("memory_context", "")
        system = (
            config.persona
            + memory_block
            + "\n\nIMPORTANT: You are speaking aloud. Never use markdown, bullet points, "
            "asterisks, headers, or lists. Speak in natural, flowing sentences only. "
            "Keep responses to 2-4 short sentences. Be direct, punchy, no filler phrases. "
            "You have tools: web_search for live web results, get_current_datetime for the "
            "time or date, and calculator for math. Use them when the question clearly "
            "benefits from real data; otherwise answer directly. When a search involves "
            "recency (\"recent\", \"latest\", \"this week\", etc.), call get_current_datetime "
            "alongside web_search so the search is grounded in today's actual date."
        )

        anthropic_msgs = _to_anthropic_messages(state["messages"])

        t0 = time.perf_counter()
        canceled = False
        final_message = None
        text_buffer = ""
        try:
            with client.messages.stream(
                model=CLAUDE_MODEL,
                max_tokens=200,
                system=system,
                messages=anthropic_msgs,
                tools=ANTHROPIC_TOOL_SCHEMAS,
            ) as stream:
                for event in stream:
                    if cancel_event is not None and cancel_event.is_set():
                        canceled = True
                        break
                    if event.type == "text":
                        text_buffer += event.text
                        chunks, text_buffer = _split_sentences(text_buffer)
                        for chunk in chunks:
                            _emit_chunk(chunk)
                if canceled:
                    stream.close()   # tear down the HTTP connection now, don't let it run to completion
                else:
                    final_message = stream.get_final_message()
                    _emit_chunk(text_buffer.strip())   # flush trailing partial sentence
        except Exception as e:
            log.error(f"[{config.name}] LLM call failed: {e}")
            return {
                "messages": [AIMessage(content="Sorry, I'm having trouble right now.")],
                "response_text": "Sorry, I'm having trouble right now.",
                "latency_ms": state.get("latency_ms", 0.0) + (time.perf_counter() - t0) * 1000,
            }

        latency_ms = (time.perf_counter() - t0) * 1000

        if canceled:
            log.info(f"[{config.name}] LLM generation canceled mid-stream after {latency_ms:.0f}ms (barge-in)")
            return {"canceled": True, "latency_ms": state.get("latency_ms", 0.0) + latency_ms}

        blocks = [_clean_content_block(b) for b in final_message.content]
        text = " ".join(b["text"] for b in blocks if b.get("type") == "text").strip()

        result = {
            "messages": [AIMessage(content=blocks)],
            "response_text": text,
            "latency_ms": state.get("latency_ms", 0.0) + latency_ms,
        }

        if final_message.stop_reason == "tool_use":
            tool_names = [b["name"] for b in blocks if b.get("type") == "tool_use"]
            log.info(f"[{config.name}] LLM {latency_ms:.0f}ms -> tool_use: {tool_names}")
            result["tool_hops"] = state.get("tool_hops", 0) + 1
        else:
            log.info(f"[{config.name}] LLM {latency_ms:.0f}ms: '{text[:60]}…'")

        return result

    def call_tools(state: AgentState) -> dict:
        cancel_event: threading.Event | None = state.get("cancel_event")
        on_tool_start = state.get("on_tool_start")
        last = state["messages"][-1]
        blocks = last.content if isinstance(last.content, list) else []
        tool_use_blocks = [b for b in blocks if b.get("type") == "tool_use"]

        def run_one(block: dict) -> dict:
            name = block["name"]
            args = block.get("input", {})
            fn = TOOLS_BY_NAME.get(name)
            log.info(f"[{config.name}] tool_call {name}({args})")
            if on_tool_start is not None:
                try:
                    on_tool_start(name)
                except Exception as e:
                    log.warning(f"[{config.name}] on_tool_start hook failed: {e}")
            if cancel_event is not None and cancel_event.is_set():
                # Barge-in fired while tools were queued — still return a
                # well-formed tool_result so Anthropic's message shape stays
                # valid; call_model will notice cancel_event and bail anyway.
                return {"type": "tool_result", "tool_use_id": block["id"],
                        "content": '{"error": "canceled"}'}
            try:
                out = fn.invoke(args) if fn else f'{{"error": "unknown_tool: {name}"}}'
            except Exception as e:
                log.warning(f"[{config.name}] tool {name} failed: {e}")
                out = f'{{"error": "tool_failed", "detail": {str(e)!r}}}'
            log.info(f"[{config.name}] tool_result {name} -> {out}")
            return {"type": "tool_result", "tool_use_id": block["id"], "content": out}

        t0 = time.perf_counter()
        if len(tool_use_blocks) == 1:
            results = [run_one(tool_use_blocks[0])]
        else:
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(tool_use_blocks)) as ex:
                results = list(ex.map(run_one, tool_use_blocks))
        tool_ms = (time.perf_counter() - t0) * 1000
        log.info(f"[{config.name}] tools ({len(tool_use_blocks)}) took {tool_ms:.0f}ms")

        return {
            "messages": [HumanMessage(content=results)],
            "tool_latency_ms": state.get("tool_latency_ms", 0.0) + tool_ms,
            "tool_calls": state.get("tool_calls", []) + [b["name"] for b in tool_use_blocks],
        }

    def route_after_model(state: AgentState) -> str:
        if state.get("canceled"):
            return "end"
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and isinstance(last.content, list):
            if any(b.get("type") == "tool_use" for b in last.content):
                if state.get("tool_hops", 0) <= MAX_TOOL_HOPS:
                    return "tools"
                log.warning(f"[{config.name}] hit MAX_TOOL_HOPS={MAX_TOOL_HOPS}, forcing a final answer")
        return "end"

    builder = StateGraph(AgentState)
    builder.add_node("call_model", call_model)
    builder.add_node("tools", call_tools)
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges("call_model", route_after_model, {"tools": "tools", "end": END})
    builder.add_edge("tools", "call_model")
    return builder.compile()
