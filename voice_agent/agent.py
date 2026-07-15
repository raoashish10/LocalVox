"""
Config-driven LangGraph reasoning node for a single voice agent.

Each agent instance is constructed with an AgentConfig. Conversation state
(the message history) is persisted via a LangGraph checkpointer rather than
tracked here — see build_agent's checkpointer param and session.py, which
shares one checkpointer and thread_id across every agent in a session, so
agents see a common conversation history instead of each starting from a
blank slate. Shared memory context (LLM-extracted facts, a separate/older
mechanism — see memory.py) is still injected per-invoke on top of that.

Tool calling: the model can call web_search / get_current_datetime /
calculator mid-turn (see tools.py). This is the standard
LangGraph tool-calling
shape — call_model -> conditional edge -> tools -> back to call_model —
built against the raw Anthropic SDK (tool schemas converted from
LangChain @tool functions) rather than the langchain_anthropic chat
model wrapper, to avoid pulling in an extra dependency this close to a
demo.

Cancellation: call_model streams the response instead of using a single
blocking create() call, and checks a cancel_event (passed via
config["configurable"], not graph state — see AgentState) between stream
events. If it's set (barge-in fired mid-generation), the stream is closed
immediately and the node returns a "canceled" result instead of text —
this is what lets a barge-in actually tear down the in-flight Anthropic
request instead of just ignoring its result once it eventually finishes.

Sentence-chunked streaming: call_model also splits the streaming text into
complete sentences as they arrive (see _split_sentences) and fires an
on_text_chunk callback (also via config["configurable"]) for each one,
instead of only exposing the full response once generation finishes.
session.py uses this to start synthesizing + playing TTS audio for sentence
1 while the model is still generating sentence 2 — the whole point being
that perceived latency is "time to first audio", not "time to full
response".
"""

import logging
import os
import re
import threading
import time
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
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
    # cancel_event / on_tool_start / on_text_chunk used to live here, but a
    # checkpointer (see build_agent) serializes the full state after every
    # step, and a threading.Event or a callable isn't serializable — they
    # now travel via config["configurable"] instead (see call_model/
    # call_tools below), which is per-invocation and never checkpointed.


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


def _text_of(content) -> str:
    """AIMessage.content is either a plain string or a list of content
    blocks (text/tool_use) — extract just the readable text, dropping
    tool-call mechanics that don't make sense replayed as another agent's
    context."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(b.get("text", "") for b in content if b.get("type") == "text").strip()
    return ""


def _as_blocks(content) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return content


def _merge_consecutive_roles(msgs: list[dict]) -> list[dict]:
    """Anthropic requires strict user/assistant alternation. The shared
    history can still produce same-role runs — e.g. two peer answers to the
    same user turn (both mapped to "assistant", see _to_anthropic_messages),
    or two "user" turns in a row when the reply between them was canceled by
    a barge-in and never recorded. Collapse consecutive same-role entries
    into one, normalizing content to blocks so plain text and tool-result
    blocks merge cleanly."""
    merged: list[dict] = []
    for m in msgs:
        if merged and merged[-1]["role"] == m["role"]:
            merged[-1]["content"] = _as_blocks(merged[-1]["content"]) + _as_blocks(m["content"])
        else:
            merged.append({"role": m["role"], "content": m["content"]})
    return merged


def _to_anthropic_messages(messages: list[BaseMessage], current_agent_name: str) -> list[dict]:
    """Convert the session's shared message history into this agent's view
    of it. All agents in a session read/write the same checkpointed thread
    (see session.py) so the conversation continues naturally no matter which
    agent a turn lands on — but Anthropic's API only has user/assistant
    roles, and a peer agent's turn is not *this* model's own prior output.

    AIMessages authored by a different agent (tagged via .name, see
    call_model below) stay on the "assistant" side of the conversation,
    reduced to plain text and prefixed with which teammate said them. They
    used to be remapped to "user" role instead, but merging then fused the
    user's real words and the peer's answer into one giant user message with
    no assistant turns at all, and models read the whole thing — teammate
    answers included — as context the user had personally just supplied
    ("thanks for sharing that!"). Keeping peer answers as attributed
    assistant turns preserves the actual question/answer shape of the
    conversation; the system prompt (see _team_context_block) explains the
    "[Answered by your teammate <name>]" convention so the model neither
    mistakes a peer's words for the user's nor for its own.

    A peer's tool mechanics are dropped: its tool_use blocks (via _text_of)
    and the tool_result user-messages that follow them — the outcome is
    already reflected in the peer's final text, and replaying orphaned
    tool_result blocks without their matching tool_use would be rejected by
    the API anyway."""
    out = []
    last_ai_was_peer = False
    for m in messages:
        if isinstance(m, HumanMessage):
            blocks = m.content if isinstance(m.content, list) else []
            has_tool_results = any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in blocks
            )
            if has_tool_results and last_ai_was_peer:
                continue   # results of a peer's tool loop — its tool_use blocks were dropped too
            out.append({"role": "user", "content": m.content})
        elif isinstance(m, AIMessage):
            if m.name and m.name != current_agent_name:
                last_ai_was_peer = True
                text = _text_of(m.content)
                if text:   # a pure tool_use hop has no text — skip it
                    out.append({"role": "assistant",
                                "content": f"[Answered by your teammate {m.name}]: {text}"})
            else:
                last_ai_was_peer = False
                out.append({"role": "assistant", "content": m.content})
    return _merge_consecutive_roles(out)


def _team_context_block(agent_config: AgentConfig, team: list[AgentConfig] | None) -> str:
    """One system-prompt paragraph of teammate awareness for multi-agent
    sessions. Without it, an agent that gets routed a turn mid-conversation
    treats the session as first contact — re-introducing itself, lecturing
    the user about what its role is or isn't, and thanking the user for
    "context" that actually came from a teammate's earlier answer. Empty
    for single-agent sessions, where none of that applies."""
    teammates = [a.name for a in (team or []) if a.agent_id != agent_config.agent_id]
    if not teammates:
        return ""
    return (
        "\n\nYou are one of several assistants sharing this single conversation with the user — "
        f"your teammate{'s' if len(teammates) > 1 else ''}: {', '.join(teammates)}. Each user turn "
        "is routed to whichever of you fits best, so earlier turns may have been answered by a "
        "teammate; those replies appear in the conversation marked \"[Answered by your teammate "
        "<name>]\" and were spoken by that teammate — not by you, and not by the user. To the user "
        "this is one continuous conversation: never re-introduce yourself, never explain what your "
        "role is or isn't, and don't thank the user for context or repeat back what a teammate "
        "already covered — just answer the current question directly, building on what's already "
        "been said. Never start your own reply with a bracket tag."
    )


def build_agent(agent_config: AgentConfig, checkpointer=None, team: list[AgentConfig] | None = None):
    """Build a compiled LangGraph for one agent with the given persona.
    checkpointer, if given, persists graph state (the message history) per
    thread_id — see session.py, which shares one checkpointer and one
    thread_id across every agent in a session so they see a common
    conversation history rather than each starting from a blank slate.
    team, if given, is the session's full agent roster — used to tell this
    agent (via the system prompt, see _team_context_block) that it shares
    the conversation with named teammates."""

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY not set")

    team_block = _team_context_block(agent_config, team)

    def call_model(state: AgentState, config: RunnableConfig) -> dict:
        from anthropic import Anthropic
        client = Anthropic(api_key=api_key)

        configurable = config.get("configurable", {})
        cancel_event: threading.Event | None = configurable.get("cancel_event")
        if cancel_event is not None and cancel_event.is_set():
            log.info(f"[{agent_config.name}] skipping LLM call — already canceled")
            return {"canceled": True}

        on_text_chunk = configurable.get("on_text_chunk")

        def _emit_chunk(chunk: str):
            if chunk and on_text_chunk is not None:
                try:
                    on_text_chunk(chunk)
                except Exception as e:
                    log.warning(f"[{agent_config.name}] on_text_chunk hook failed: {e}")

        memory_block = state.get("memory_context", "")
        system = (
            agent_config.persona
            + team_block
            + memory_block
            + "\n\nIMPORTANT: You are speaking aloud. Never use markdown, bullet points, "
            "asterisks, headers, or lists. Speak in natural, flowing sentences only. "
            "Keep responses to 2-4 short sentences. Be direct, punchy, no filler phrases. "
            "You have tools: web_search for live web results, get_current_datetime for the "
            "time or date, and calculator for math. Use them when the question clearly "
            "benefits from real data; otherwise answer directly. When a search involves "
            "recency (\"recent\", \"latest\", \"this week\", etc.), call get_current_datetime "
            "alongside web_search so the search is grounded in today's actual date. "
            "Before you call any tool, FIRST say one short, natural sentence telling the user "
            "what you're about to look up (for example, \"Let me look that up.\"), and only then "
            "call the tool — in that same turn, not a later one. This preface is spoken while the "
            "tool runs, so it must come before the tool call, never after. Once the tool's "
            "results come back, just give the answer directly; do not say you searched or repeat "
            "your preface."
        )

        anthropic_msgs = _to_anthropic_messages(state["messages"], agent_config.name)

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
            log.error(f"[{agent_config.name}] LLM call failed: {e}")
            return {
                "messages": [AIMessage(content="Sorry, I'm having trouble right now.")],
                "response_text": "Sorry, I'm having trouble right now.",
                "latency_ms": state.get("latency_ms", 0.0) + (time.perf_counter() - t0) * 1000,
            }

        latency_ms = (time.perf_counter() - t0) * 1000

        if canceled:
            log.info(f"[{agent_config.name}] LLM generation canceled mid-stream after {latency_ms:.0f}ms (barge-in)")
            return {"canceled": True, "latency_ms": state.get("latency_ms", 0.0) + latency_ms}

        blocks = [_clean_content_block(b) for b in final_message.content]
        text = " ".join(b["text"] for b in blocks if b.get("type") == "text").strip()

        result = {
            "messages": [AIMessage(content=blocks, name=agent_config.name)],
            "response_text": text,
            "latency_ms": state.get("latency_ms", 0.0) + latency_ms,
        }

        if final_message.stop_reason == "tool_use":
            tool_names = [b["name"] for b in blocks if b.get("type") == "tool_use"]
            log.info(f"[{agent_config.name}] LLM {latency_ms:.0f}ms -> tool_use: {tool_names}")
            result["tool_hops"] = state.get("tool_hops", 0) + 1
        else:
            log.info(f"[{agent_config.name}] LLM {latency_ms:.0f}ms: '{text[:60]}…'")

        return result

    def call_tools(state: AgentState, config: RunnableConfig) -> dict:
        configurable = config.get("configurable", {})
        cancel_event: threading.Event | None = configurable.get("cancel_event")
        on_tool_start = configurable.get("on_tool_start")
        last = state["messages"][-1]
        blocks = last.content if isinstance(last.content, list) else []
        tool_use_blocks = [b for b in blocks if b.get("type") == "tool_use"]

        def run_one(block: dict) -> dict:
            name = block["name"]
            args = block.get("input", {})
            fn = TOOLS_BY_NAME.get(name)
            log.info(f"[{agent_config.name}] tool_call {name}({args})")
            if on_tool_start is not None:
                try:
                    on_tool_start(name)
                except Exception as e:
                    log.warning(f"[{agent_config.name}] on_tool_start hook failed: {e}")
            if cancel_event is not None and cancel_event.is_set():
                # Barge-in fired while tools were queued — still return a
                # well-formed tool_result so Anthropic's message shape stays
                # valid; call_model will notice cancel_event and bail anyway.
                return {"type": "tool_result", "tool_use_id": block["id"],
                        "content": '{"error": "canceled"}'}
            try:
                out = fn.invoke(args) if fn else f'{{"error": "unknown_tool: {name}"}}'
            except Exception as e:
                log.warning(f"[{agent_config.name}] tool {name} failed: {e}")
                out = f'{{"error": "tool_failed", "detail": {str(e)!r}}}'
            log.info(f"[{agent_config.name}] tool_result {name} -> {out}")
            return {"type": "tool_result", "tool_use_id": block["id"], "content": out}

        t0 = time.perf_counter()
        if len(tool_use_blocks) == 1:
            results = [run_one(tool_use_blocks[0])]
        else:
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(tool_use_blocks)) as ex:
                results = list(ex.map(run_one, tool_use_blocks))
        tool_ms = (time.perf_counter() - t0) * 1000
        log.info(f"[{agent_config.name}] tools ({len(tool_use_blocks)}) took {tool_ms:.0f}ms")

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
                log.warning(f"[{agent_config.name}] hit MAX_TOOL_HOPS={MAX_TOOL_HOPS}, forcing a final answer")
        return "end"

    builder = StateGraph(AgentState)
    builder.add_node("call_model", call_model)
    builder.add_node("tools", call_tools)
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges("call_model", route_after_model, {"tools": "tools", "end": END})
    builder.add_edge("tools", "call_model")
    return builder.compile(checkpointer=checkpointer)
