"""
Pluggable LLM backends for the LangGraph reasoning node (agent.py).

Same pattern as stt.py/tts.py: a local backend is the default, a cloud
backend is available alongside it for benchmarking/fallback, and the choice
is per-session and live-switchable (LLM_BACKEND env var + set_llm_backend,
mirroring STT_BACKEND + set_stt_backend in server.py).

  local   — MLX, on-device (Apple Silicon only). Default: mlx-lm running a
            quantized instruct model (LOCAL_LLM_MODEL, default
            Qwen2.5-7B-Instruct-4bit) — chosen because its chat template
            supports tool calling out of the box, which agent.py's
            web_search/get_current_datetime/calculator loop depends on.
  claude  — Anthropic Claude Haiku (cloud). The previous hardcoded default;
            kept as the quality/tool-calling reference and as an explicit
            opt-in, the same role Deepgram/Cartesia play for STT/TTS.

Both backends implement the same stream_chat() contract: given a system
prompt, an Anthropic-shaped message list (what agent.py's
_to_anthropic_messages already builds) and Anthropic-shaped tool schemas
(tools.py's ANTHROPIC_TOOL_SCHEMAS), stream raw text deltas via
on_text_delta — agent.py does its own sentence-splitting/TTS-chunking on
top of these, backend-agnostic — and return an LLMResult whose `blocks` are
in the same Anthropic content-block shape agent.py already builds
AIMessage(content=blocks) from. Nothing downstream (call_tools,
_to_anthropic_messages, the checkpointer) needs to know which backend ran.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

log = logging.getLogger(__name__)

LLM_BACKEND = os.getenv("LLM_BACKEND", "local").strip().lower()
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "mlx-community/Qwen2.5-7B-Instruct-4bit")
CLAUDE_MODEL = "claude-haiku-4-5-20251001"


@dataclass
class LLMBackendMeta:
    backend_id: str
    label: str
    description: str


LLM_BACKEND_META: dict[str, LLMBackendMeta] = {
    "local": LLMBackendMeta(
        backend_id="local",
        label="Local (MLX)",
        description=f"{LOCAL_LLM_MODEL} on-device via MLX — no network hop. Apple Silicon only.",
    ),
    "claude": LLMBackendMeta(
        backend_id="claude",
        label="Claude Haiku (cloud)",
        description="Anthropic Claude Haiku. Needs ANTHROPIC_API_KEY.",
    ),
}


@dataclass
class LLMResult:
    blocks: list[dict] = field(default_factory=list)   # Anthropic content-block shape
    stop_reason: str = "end_turn"                       # "end_turn" | "tool_use"
    canceled: bool = False


class LLMError(RuntimeError):
    """Raised by a backend on a call failure; agent.py turns this (and any
    other exception from stream_chat) into the spoken "having trouble"
    fallback, same as a bare Anthropic API exception did before backends
    were pluggable."""


def is_available(backend_id: str) -> bool:
    """Surfaced via GET /llm_backends so the UI never offers a backend that
    would just silently fail — the same reasoning as STT's
    _stt_backend_available."""
    if backend_id == "claude":
        return bool(os.environ.get("ANTHROPIC_API_KEY", ""))
    if backend_id == "local":
        if platform.system() != "Darwin":
            return False
        try:
            import mlx_lm  # noqa: F401
            return True
        except ImportError:
            return False
    return False


def stream_chat(backend_id: str, *, system: str, messages: list[dict], tools: list[dict],
                 on_text_delta: Callable[[str], None],
                 cancel_event: "threading.Event | None") -> LLMResult:
    backend_id = (backend_id or LLM_BACKEND).strip().lower()
    if backend_id == "claude":
        return _claude_stream_chat(system=system, messages=messages, tools=tools,
                                    on_text_delta=on_text_delta, cancel_event=cancel_event)
    if backend_id == "local":
        return _local_stream_chat(system=system, messages=messages, tools=tools,
                                   on_text_delta=on_text_delta, cancel_event=cancel_event)
    raise LLMError(f"Unknown LLM backend: {backend_id!r}")


# ── Claude (cloud) ────────────────────────────────────────────────────────────

def _claude_stream_chat(*, system, messages, tools, on_text_delta, cancel_event) -> LLMResult:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise LLMError("ANTHROPIC_API_KEY not set")
    from anthropic import Anthropic
    client = Anthropic(api_key=api_key)

    try:
        with client.messages.stream(
            model=CLAUDE_MODEL, max_tokens=200, system=system, messages=messages, tools=tools,
        ) as stream:
            for event in stream:
                if cancel_event is not None and cancel_event.is_set():
                    stream.close()   # tear down the HTTP connection now, don't let it run to completion
                    return LLMResult(canceled=True)
                if event.type == "text":
                    on_text_delta(event.text)
            final_message = stream.get_final_message()
    except Exception as e:
        raise LLMError(str(e)) from e

    blocks = [_clean_anthropic_block(b) for b in final_message.content]
    return LLMResult(blocks=blocks, stop_reason=final_message.stop_reason or "end_turn")


def _clean_anthropic_block(block) -> dict:
    """Anthropic response content blocks (TextBlock/ToolUseBlock) carry
    response-only fields .model_dump() includes but the messages input
    schema rejects — keep only the fields the input schema actually
    accepts, so this block round-trips cleanly into the next request."""
    if block.type == "text":
        return {"type": "text", "text": block.text}
    if block.type == "tool_use":
        return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
    return block.model_dump()


# ── Local (MLX) ───────────────────────────────────────────────────────────────

_local_model = None
_local_tokenizer = None
_local_lock = threading.Lock()


def _get_local_model():
    global _local_model, _local_tokenizer
    if _local_model is None:
        with _local_lock:
            if _local_model is None:
                from mlx_lm import load
                log.info(f"Loading local LLM {LOCAL_LLM_MODEL}…")
                t0 = time.perf_counter()
                _local_model, _local_tokenizer = load(LOCAL_LLM_MODEL)
                log.info(f"Local LLM loaded in {(time.perf_counter() - t0) * 1000:.0f}ms")
    return _local_model, _local_tokenizer


_TOOL_CALL_OPEN = "<tool_call>"
_TOOL_CALL_CLOSE = "</tool_call>"


def _anthropic_tools_to_openai(tools: list[dict]) -> list[dict]:
    """mlx-lm chat templates (Qwen2.5 and most other tool-calling models)
    follow the OpenAI function-calling convention, not Anthropic's — convert
    tools.py's ANTHROPIC_TOOL_SCHEMAS shape into that."""
    return [
        {"type": "function", "function": {
            "name": t["name"], "description": t.get("description", ""),
            "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
        }}
        for t in tools
    ]


def _anthropic_messages_to_chat(system: str, messages: list[dict]) -> list[dict]:
    """Anthropic-shaped messages (agent.py's _to_anthropic_messages output)
    -> OpenAI-style chat messages, for the same reason as
    _anthropic_tools_to_openai above."""
    out = [{"role": "system", "content": system}]
    for m in messages:
        role, content = m["role"], m["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        text_parts = []
        tool_calls = []
        tool_results = []
        for block in content:
            btype = block.get("type")
            if btype == "text":
                text_parts.append(block["text"])
            elif btype == "tool_use":
                tool_calls.append({
                    "id": block["id"], "type": "function",
                    "function": {"name": block["name"], "arguments": json.dumps(block["input"])},
                })
            elif btype == "tool_result":
                tool_results.append(block)
        if tool_results:
            # Anthropic packs tool results into a "user" message; OpenAI-style
            # templates want one "tool" message per result instead.
            for tr in tool_results:
                out.append({"role": "tool", "tool_call_id": tr["tool_use_id"], "content": tr.get("content", "")})
            continue
        entry = {"role": role, "content": " ".join(text_parts)}
        if tool_calls:
            entry["tool_calls"] = tool_calls
        out.append(entry)
    return out


def _local_stream_chat(*, system, messages, tools, on_text_delta, cancel_event) -> LLMResult:
    if platform.system() != "Darwin":
        raise LLMError("local LLM backend requires MLX (Apple Silicon only)")
    try:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
    except ImportError as e:
        raise LLMError(f"mlx-lm not installed: {e}") from e

    try:
        model, tokenizer = _get_local_model()
        chat_messages = _anthropic_messages_to_chat(system, messages)
        openai_tools = _anthropic_tools_to_openai(tools) if tools else None
        prompt = tokenizer.apply_chat_template(
            chat_messages, tools=openai_tools, add_generation_prompt=True,
        )
        sampler = make_sampler(temp=0.6)

        buffer = ""              # full raw generation so far, tags included
        spoken_up_to = 0          # buffer index already forwarded to on_text_delta
        spoken_parts: list[str] = []
        tool_call_texts: list[str] = []
        in_tool_call = False
        # Withhold this many trailing chars from emission at all times — enough
        # that "<tool_call>" (or its closing tag) can never be split across an
        # emitted/withheld boundary and accidentally get spoken aloud.
        holdback = max(len(_TOOL_CALL_OPEN), len(_TOOL_CALL_CLOSE))

        for response in stream_generate(model, tokenizer, prompt, max_tokens=400, sampler=sampler):
            if cancel_event is not None and cancel_event.is_set():
                return LLMResult(canceled=True)
            buffer += response.text

            while True:
                if not in_tool_call:
                    idx = buffer.find(_TOOL_CALL_OPEN, spoken_up_to)
                    safe_end = (len(buffer) - holdback) if idx == -1 else idx
                    if safe_end > spoken_up_to:
                        chunk = buffer[spoken_up_to:safe_end]
                        spoken_parts.append(chunk)
                        on_text_delta(chunk)
                        spoken_up_to = safe_end
                    if idx == -1:
                        break
                    spoken_up_to = idx + len(_TOOL_CALL_OPEN)
                    in_tool_call = True
                else:
                    idx = buffer.find(_TOOL_CALL_CLOSE, spoken_up_to)
                    if idx == -1:
                        break
                    tool_call_texts.append(buffer[spoken_up_to:idx].strip())
                    spoken_up_to = idx + len(_TOOL_CALL_CLOSE)
                    in_tool_call = False
    except LLMError:
        raise
    except Exception as e:
        raise LLMError(str(e)) from e

    if not in_tool_call and spoken_up_to < len(buffer):
        tail = buffer[spoken_up_to:]
        spoken_parts.append(tail)
        on_text_delta(tail)
    elif in_tool_call:
        log.warning("local LLM generation ended mid <tool_call> (truncated by max_tokens?) — dropping it")

    blocks = []
    text = "".join(spoken_parts).strip()
    if text:
        blocks.append({"type": "text", "text": text})

    for i, raw in enumerate(tool_call_texts):
        try:
            call = json.loads(raw)
            blocks.append({
                "type": "tool_use", "id": f"local_call_{i}",
                "name": call["name"], "input": call.get("arguments", {}),
            })
        except (json.JSONDecodeError, KeyError) as e:
            log.warning(f"local LLM emitted an unparseable tool_call ({e}): {raw!r}")

    stop_reason = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
    return LLMResult(blocks=blocks, stop_reason=stop_reason)
