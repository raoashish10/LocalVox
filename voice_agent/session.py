"""
Multi-agent session with streaming TTS, interruption support, and inference metrics.

Metrics emitted per turn:
  - model_load_ms: non-zero only when the TTS model was cold-loaded this turn
  - ttfa_ms: TTS-only latency — first sentence handed to TTS → first audio chunk
             (excludes LLM generate time; cold model load tracked as model_load_ms)
  - latency_ms: LLM inference time (already tracked)
"""

from __future__ import annotations
import asyncio
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Awaitable

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from agent_factory import AgentConfig
from agent import build_agent
from router import route, rewrite_query
from memory import SharedMemory
from tracing import Trace

log = logging.getLogger(__name__)


@dataclass
class TurnEvent:
    kind: str   # routing|turn_start|tool_call|text_chunk|turn_text|audio_chunk|audio_end|no_match|interrupted
    agent: AgentConfig | None = None
    text: str = ""
    audio: bytes = b""
    latency_ms: float = 0.0
    routing_reason: str = ""
    ttfa_ms: float = 0.0        # TTS input→first-audio latency (ms); excludes LLM time
    model_load_ms: float = 0.0  # >0 only when model was cold-loaded this turn
    tool_calls: list = field(default_factory=list)   # tool names invoked this turn
    tool_latency_ms: float = 0.0
    trace: dict = field(default_factory=dict)   # mic/vad/stt/llm/tts waterfall — set on "audio_end" only
    turn_id: str = ""   # unique per agent-response. A canceled turn's TTS task can still
                          # have audio_chunks in flight when the *next* turn's turn_start
                          # already fired (start_turn only waits up to 2s for the old task
                          # to wind down) — the client compares this against whatever
                          # turn_id its own turn_start last set, so stale chunks get
                          # dropped by identity rather than by fragile arrival-order timing.


EventCallback = Callable[[TurnEvent], Awaitable[None]]


class MultiAgentSession:
    def __init__(self, agents: list[AgentConfig]):
        self.agents = agents
        self._agent_map = {a.agent_id: a for a in agents}
        # One checkpointer, one thread_id, shared across every agent in this
        # session — LangGraph persists each graph's message-history state
        # per thread, so using the same thread_id for all agents means they
        # read/append to one common conversation instead of each maintaining
        # an isolated history that only knows about its own turns. In-memory
        # only (MemorySaver) for now — lost on server restart; a durable
        # backend (e.g. SqliteSaver) is a drop-in swap here later.
        self._checkpointer = MemorySaver()
        self._thread_id = str(uuid.uuid4())
        self._graphs = {a.agent_id: build_agent(a, checkpointer=self._checkpointer, team=agents) for a in agents}
        self._memory = SharedMemory()
        # Lightweight running transcript of (speaker, text) turns — "User" for the
        # user, the agent name for a response. Consumed by rewrite_query to resolve
        # vague follow-ups ("give me more of those") into standalone routing queries.
        self._history: list[tuple[str, str]] = []
        self._stop_event = threading.Event()
        self.tts_active = False   # True while TTS audio is actively streaming to the client
        self.vocab_bias = ""      # active ASR vocab-bias string; read live per transcription
        self.user_vocab: list[str] = []   # the user's typed keywords (editable live via set_vocab)
        self.exa_vocab: list[str] = []    # Exa-discovered terms from session start, preserved across edits
        # "" = use the process-wide STT_BACKEND default (see server.py's
        # _transcribe_pcm_f32, which falls back to it when this is empty).
        # server.py's start_session resolves this to the real default value right
        # after construction, so it's never actually left empty in practice —
        # kept "" here (rather than importing server.STT_BACKEND) purely to avoid
        # a circular import, since server.py already imports this module.
        self.stt_backend = ""
        # Same pattern as stt_backend, for the LLM (see llm.py) — resolved to
        # llm.LLM_BACKEND by server.py's start_session, live-switchable via
        # "set_llm_backend".
        self.llm_backend = ""

    def interrupt(self):
        self._stop_event.set()
        log.info("Session interrupted")

    def update_voice(self, agent_id: str, voice: str):
        agent = self._agent_map.get(agent_id)
        if agent:
            agent.voice_id = voice
            log.info(f"[{agent.name}] voice → {voice}")

    def update_model(self, agent_id: str, model_id: str):
        agent = self._agent_map.get(agent_id)
        if agent:
            from tts import MODEL_META, default_voice
            agent.model_id = model_id
            agent.voice_id = default_voice(model_id)
            agent.voice_label = MODEL_META[model_id].voices[0]["label"] if MODEL_META[model_id].voices else model_id
            log.info(f"[{agent.name}] model → {model_id}")

    async def handle_prompt(self, prompt: str, on_event: EventCallback, trace: Trace | None = None):
        # `trace` carries mic/VAD/STT spans already recorded upstream (see
        # server.py's _finalize_barge_in) so this turn's LLM/TTS spans land
        # in the same waterfall. A typed "prompt" message has no upstream
        # audio and passes None — start a fresh trace here instead, so
        # typed turns still get an LLM+TTS trace (just without the earlier
        # stages, which correctly never happened).
        if trace is None:
            trace = Trace()

        # A FRESH event per turn, ASSIGNED rather than cleared: interrupt()
        # always targets the newest turn via self._stop_event, while a previous
        # turn that outlived start_turn's wind-down timeout keeps checking its
        # own (still-set) event captured below. Clearing one shared event here
        # used to *revive* that old turn's TTS loop mid-unwind — its audio
        # chunks kept streaming to the client well into the next turn.
        stop_event = threading.Event()
        self._stop_event = stop_event

        loop = asyncio.get_event_loop()
        if len(self.agents) == 1:
            # Routing is only ever "which agent" — with exactly one, that
            # question has one answer. Skipping the LLM round-trip here saves
            # ~1-1.5s of pure dead air on every single-agent turn. (No routing
            # means no need to rewrite the query for the router either.)
            matches = [{"agent_id": self.agents[0].agent_id, "reason": ""}]
        else:
            # The router is stateless — it sees only the prompt. Rewrite a vague
            # follow-up ("yes, give me more of those") into a standalone query
            # using conversation history first, so it routes on real intent
            # rather than guessing. Best-effort: falls back to `prompt` on first
            # turn / any failure. The agent itself still gets the ORIGINAL prompt
            # (it resolves references naturally from its shared history).
            routing_query = await loop.run_in_executor(None, rewrite_query, prompt, list(self._history))
            matches = await loop.run_in_executor(None, route, routing_query, self.agents)

        # Record the user turn AFTER the rewrite (which needs only prior turns).
        self._history.append(("User", prompt))

        if not matches:
            await on_event(TurnEvent(kind="no_match", text="No agent matched this prompt."))
            return

        seen = set()
        last_response: tuple[str, str] | None = None

        for match in matches:
            if stop_event.is_set():
                await on_event(TurnEvent(kind="interrupted"))
                return

            if match["agent_id"] in seen:
                continue
            seen.add(match["agent_id"])

            agent = self._agent_map.get(match["agent_id"])
            if not agent:
                continue

            turn_id = str(uuid.uuid4())

            reason = match.get("reason", "")
            await on_event(TurnEvent(kind="routing", agent=agent, routing_reason=reason, turn_id=turn_id))
            await on_event(TurnEvent(kind="turn_start", agent=agent, turn_id=turn_id))

            if last_response:
                prev_name, prev_text = last_response
                user_msg = (
                    f"{prompt}\n\n"
                    f"[{prev_name} just said: \"{prev_text}\" — "
                    f"react briefly or add your angle in 1 sentence.]"
                )
            else:
                user_msg = prompt

            def on_tool_start(tool_name: str, _agent=agent) -> None:
                # Called from a worker thread (call_tools runs off the event
                # loop, sometimes from its own nested thread pool for parallel
                # tool calls) — run_coroutine_threadsafe is the safe bridge back.
                asyncio.run_coroutine_threadsafe(
                    on_event(TurnEvent(kind="tool_call", agent=_agent, text=tool_name, turn_id=turn_id)), loop
                )

            # Sentence-chunk pipeline: call_model (invoked in a background thread
            # below) pushes each completed sentence into this queue the instant
            # it's generated. _stream_tts_chunks, running concurrently as its own
            # task, synthesizes + streams TTS for each chunk in arrival order —
            # audio for sentence 1 can already be playing while the LLM is still
            # generating sentence 2, instead of waiting for the full response.
            chunk_queue: asyncio.Queue[str | None] = asyncio.Queue()

            def on_text_chunk(chunk_text: str, _agent=agent) -> None:
                # "text_chunk" dispatches the instant the sentence is generated —
                # deliberately NOT paced by _stream_tts_chunks's consumer loop,
                # since that loop blocks on (slow) TTS synthesis per chunk. If
                # text dispatch waited on that loop, a later "turn_text" (sent
                # as soon as the LLM result is known, which is fast) could race
                # ahead of still-undispatched text_chunks and arrive first —
                # and the client, having already applied turn_text's full text,
                # would then wrongly re-append those late chunks on top of it.
                asyncio.run_coroutine_threadsafe(
                    on_event(TurnEvent(kind="text_chunk", agent=_agent, text=chunk_text, turn_id=turn_id)), loop
                )
                loop.call_soon_threadsafe(chunk_queue.put_nowait, chunk_text)

            self.tts_active = True
            tts_task = asyncio.create_task(
                _stream_tts_chunks(agent, chunk_queue, stop_event, on_event, turn_id, trace)
            )
            try:
                # Only the new message goes in "messages" — the checkpointer
                # (shared across all agents, see __init__) already holds
                # everything said so far on this thread, and LangGraph's
                # add_messages reducer appends this one onto it rather than
                # replacing it.
                with trace.span("llm", agent=agent.name, backend=self.llm_backend or "local"):
                    state = await loop.run_in_executor(None, self._graphs[agent.agent_id].invoke, {
                        "messages": [HumanMessage(content=user_msg)],
                        "memory_context": self._memory.context_block(),
                        "response_text": "",
                        "latency_ms": 0.0,
                        "tool_latency_ms": 0.0,
                        "tool_calls": [],
                        "tool_hops": 0,
                        "canceled": False,
                    }, {
                        "configurable": {
                            "thread_id": self._thread_id,
                            # Per-invocation plumbing, not conversation state — kept out of
                            # AgentState because the checkpointer serializes graph state
                            # after every step, and neither a threading.Event nor a
                            # callable is serializable.
                            "cancel_event": stop_event,
                            "on_tool_start": on_tool_start,
                            "on_text_chunk": on_text_chunk,
                            "llm_backend": self.llm_backend,
                        },
                    })
            finally:
                await chunk_queue.put(None)   # sentinel: no more sentences this turn

            if state.get("canceled") or stop_event.is_set():
                log.info(f"[{agent.name}] turn canceled by barge-in mid-generation")
                await tts_task
                self.tts_active = False
                await on_event(TurnEvent(kind="interrupted"))
                return

            text = state["response_text"]
            llm_ms = state["latency_ms"]
            tool_calls = state.get("tool_calls", [])
            tool_ms = state.get("tool_latency_ms", 0.0)
            # The AIMessage call_model returned is already part of "state"
            # (LangGraph merged it via the add_messages reducer) and already
            # checkpointed under self._thread_id — nothing to append here.
            last_response = (agent.name, text)
            self._history.append((agent.name, text))   # feeds rewrite_query on later turns

            # Fire-and-forget: extract_and_store makes its own Anthropic call,
            # and blocking turn_text on it meant a fast reply could sit waiting
            # on an invisible background API call the user has no reason to
            # wait for — memory doesn't need to be ready before "turn_text" is.
            # run_in_executor already returns a Future (not a coroutine), so it
            # schedules on its own without needing create_task/await.
            loop.run_in_executor(
                None, self._memory.extract_and_store, agent.name, prompt, text
            )

            if tool_calls:
                log.info(f"[{agent.name}] turn used tools {tool_calls} "
                         f"(+{tool_ms:.0f}ms of {llm_ms:.0f}ms total LLM time)")

            # Full text + metadata for history/logging/tool badges, sent as soon
            # as the LLM result is known — the actual words already reached the
            # client via "text_chunk" events, so this doesn't wait for the
            # (possibly still-streaming) audio to finish.
            await on_event(TurnEvent(
                kind="turn_text", agent=agent, text=text, latency_ms=llm_ms,
                tool_calls=tool_calls, tool_latency_ms=tool_ms, turn_id=turn_id,
            ))

            tts_interrupted = await tts_task   # audio may still be streaming — let it finish
            self.tts_active = False

            if tts_interrupted:
                await on_event(TurnEvent(kind="interrupted"))
                return


async def _stream_tts_chunks(agent: AgentConfig, chunk_queue: "asyncio.Queue[str | None]",
                              stop_event: threading.Event,
                              on_event: EventCallback, turn_id: str, trace: Trace) -> bool:
    """Consume sentence-text chunks as the LLM generates them (queued by
    on_text_chunk, which also dispatches "text_chunk" to the client directly —
    this loop is audio-only) and synthesize + stream TTS for each chunk in
    arrival order. Runs concurrently with the LLM still generating later
    sentences, so ttfa_ms measures time-to-first-sentence-audio rather than
    time-to-full-response-audio.

    The TTFA clock starts when the FIRST sentence is dequeued for synthesis, not
    at coroutine entry — this loop otherwise blocks on chunk_queue.get() while
    Claude streams sentence 1, and folding that LLM generate time into TTFA would
    make it an LLM+TTS number. TTFA is thus the TTS engine's own input→first-audio
    latency; the one-off cold model load is subtracted out and reported separately
    as model_load_ms."""
    from tts import get_model, get_load_stats

    model_id = agent.model_id
    tts_model = get_model(model_id)
    loop = asyncio.get_event_loop()

    stats_before = get_load_stats(model_id)
    was_loaded = stats_before.loaded
    t_start = None            # set on the first dequeued sentence, NOT here — see docstring
    tts_span_start = None     # same moment as t_start, but on Trace's monotonic() clock
    first_audio = True
    interrupted = False

    while True:
        chunk_text = await chunk_queue.get()
        if chunk_text is None:   # sentinel: LLM is done generating this turn
            break
        if stop_event.is_set():
            interrupted = True
            break

        if t_start is None:      # first real sentence of this turn → start the TTS-only clock
            t_start = time.perf_counter()
            tts_span_start = time.monotonic()

        # "text_chunk" already dispatched from on_text_chunk (session.py's
        # handle_prompt) the instant this sentence was generated — this loop
        # only handles audio, which lags behind on its own pace. The first
        # audio piece of each sentence also carries that sentence's text
        # (see TurnEvent.text below), so the client can reveal it in sync
        # with when the audio actually starts playing rather than as soon
        # as the (much earlier) "text_chunk" event arrived.
        audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        first_piece_of_sentence = True

        def _generate(text=chunk_text):
            try:
                for piece in tts_model.stream(text, agent.voice_id, stop_event=stop_event):
                    loop.call_soon_threadsafe(audio_queue.put_nowait, piece)
            except Exception as e:
                log.error(f"TTS generation error [{model_id}]: {e}")
            finally:
                loop.call_soon_threadsafe(audio_queue.put_nowait, None)

        threading.Thread(target=_generate, daemon=True).start()

        while True:
            audio = await audio_queue.get()
            if audio is None:
                break
            if stop_event.is_set():
                interrupted = True
                break

            ttfa = 0.0
            load_ms = 0.0
            if first_audio:
                stats_after = get_load_stats(model_id)
                if not was_loaded and stats_after.loaded:
                    load_ms = stats_after.load_ms
                # TTS-only: on a cold turn the one-off model import runs inside
                # stream() (after t_start), so subtract it — TTFA stays a warm-path
                # synthesis latency and the cold cost lives in model_load_ms.
                ttfa = (time.perf_counter() - t_start) * 1000 - load_ms
                log.info(f"[{agent.name}/{model_id}] TTFA {ttfa:.0f}ms" +
                         (f"  cold-load {load_ms:.0f}ms" if load_ms else ""))
                first_audio = False

            await on_event(TurnEvent(
                kind="audio_chunk",
                agent=agent,
                audio=audio,
                text=chunk_text if first_piece_of_sentence else "",
                ttfa_ms=ttfa,
                model_load_ms=load_ms,
                turn_id=turn_id,
            ))
            first_piece_of_sentence = False

        if interrupted:
            break

    if not interrupted:
        if tts_span_start is not None:
            trace.record("tts", tts_span_start, time.monotonic(), model=model_id)
        await on_event(TurnEvent(kind="audio_end", agent=agent, turn_id=turn_id, trace=trace.to_dict()))

    return interrupted
