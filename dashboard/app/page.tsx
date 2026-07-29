"use client";

import { useState, useRef, useCallback, useEffect } from "react";
import AgentCard, { ModelInfo } from "@/components/AgentCard";
import MessageFeed from "@/components/MessageFeed";
import SessionInput, { AgentDef } from "@/components/SessionInput";
import PromptInput from "@/components/PromptInput";
import StatusBar from "@/components/StatusBar";
import Sidebar from "@/components/Sidebar";
import ToolsBar, { ToolInfo } from "@/components/ToolsBar";

export type Agent = {
  agent_id: string;
  name: string;
  persona: string;
  voice_id: string;
  voice_label: string;
  model_id: string;
  model_label: string;
  model_size_mb: number;
  color: string;
  ttfa_ms: number;
  model_load_ms: number;
};

export type TraceSpan = {
  name: string;         // "mic+vad" | "stt" | "llm" | "tts"
  start_ms: number;     // offset from the utterance's start (VAD onset, or turn start for typed prompts)
  duration_ms: number;
  [key: string]: string | number;   // extra per-span metadata (e.g. stt's "backend")
};

export type Trace = { spans: TraceSpan[]; total_ms: number };

export type Message = {
  id: string;
  agent_id: string;
  agent_name: string;
  color: string;
  text: string;
  latency_ms: number;
  routing_reason: string;
  isUser?: boolean;
  tool_calls?: string[];
  trace?: Trace;   // mic/vad/stt/llm/tts waterfall, attached on "audio_end"
};

export type SttBackendInfo = { id: string; label: string; description: string; available: boolean };
export type LlmBackendInfo = { id: string; label: string; description: string; available: boolean };

export type SessionState = "defining" | "starting" | "ready" | "thinking" | "speaking" | "error";
export type MicState = "idle" | "listening" | "transcribing";

export type SessionEntry = {
  id: string;
  name: string;
  agentDefs: AgentDef[];   // user-defined agent specs
  vocab: string;           // user-supplied ASR vocab bias (comma-separated important words)
  exaVocab: string[];      // Exa-discovered terms seeded from vocab, read-only — set at session
                           // start and refreshed (unchanged) on every "vocab_updated" ack
  sttBackend: string;      // active STT backend for this session ("" until /session/start resolves it)
  llmBackend: string;      // active LLM backend for this session ("" until /session/start resolves it)
  agents: Agent[];
  messages: Message[];
  state: SessionState;
  backendId: string | null; // backend session_id
  error: string;
  activeAgentId: string | null;
  micState: MicState;
  liveTranscript: string;   // live partial transcript while micState === "listening"
  activeTools: string[];    // tool names currently executing this turn (live, pre-turn_text)
  awaitingReply: boolean;   // true from "routing" until the reply bubble is flushed into messages
  listeningEnabled: boolean; // false pauses hands-free listening AND barge-in (mic_frame gate)
};

const API = "http://localhost:8000";
let _counter = 0;
const uid = () => `s${++_counter}`;

function makeSession(name: string, agentDefs: AgentDef[], vocab: string): SessionEntry {
  return {
    id: uid(),
    name,
    agentDefs,
    vocab,
    exaVocab: [],
    sttBackend: "",
    llmBackend: "",
    agents: [],
    messages: [],
    state: "defining",
    backendId: null,
    error: "",
    activeAgentId: null,
    micState: "idle",
    liveTranscript: "",
    activeTools: [],
    awaitingReply: false,
    listeningEnabled: false,   // voice mode starts OFF — the user clicks "Start" to enable it
  };
}

export default function Home() {
  const [sessions, setSessions] = useState<SessionEntry[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  // "new" means the creation form is open for a brand-new session not yet in the list
  const [creating, setCreating] = useState(false);
  const [tools, setTools] = useState<ToolInfo[]>([]);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [sttBackends, setSttBackends] = useState<SttBackendInfo[]>([]);
  const [llmBackends, setLlmBackends] = useState<LlmBackendInfo[]>([]);

  // Tools, TTS models, STT backends, and LLM backends are all global (every
  // session shares the same registry/available-backends), so fetch once.
  // /models, /stt_backends, and /llm_backends are all the source of truth
  // for what's ACTUALLY usable server-side (checking real deps/API keys) —
  // a hardcoded frontend copy of any of them previously went stale exactly
  // once already (the TTS model dropdown), so none is ever duplicated
  // locally again.
  useEffect(() => {
    fetch(`${API}/tools`).then((r) => r.json()).then(setTools).catch(() => {});
    fetch(`${API}/models`).then((r) => r.json()).then(setModels).catch(() => {});
    fetch(`${API}/stt_backends`).then((r) => r.json()).then(setSttBackends).catch(() => {});
    fetch(`${API}/llm_backends`).then((r) => r.json()).then(setLlmBackends).catch(() => {});
  }, []);

  // Per-session refs — keyed by session id
  const wsRefs = useRef<Record<string, WebSocket>>({});
  const sendingRef = useRef<Record<string, boolean>>({});  // prevents double-send per session
  const audioCtxRefs = useRef<Record<string, AudioContext | null>>({});
  const nextPlayTimeRefs = useRef<Record<string, number>>({});
  const msgCounterRef = useRef(0);
  const pendingReasonRefs = useRef<Record<string, string>>({});
  // Tracks the message id currently being built for (session, agent) this
  // turn — revealChunkText (see below) creates it on the first sentence and
  // appends on subsequent ones. Cleared on "turn_start" so the next turn
  // starts fresh.
  const activeMsgIdRefs = useRef<Record<string, Record<string, string>>>({});
  const agentMapRefs = useRef<Record<string, Record<string, Agent>>>({});
  // "turn_text" (latency/tool badges) can arrive before that turn's bubble
  // exists yet — its text is revealed in sync with audio playback, which may
  // still be a beat behind. Stashed here and applied the moment the bubble
  // is created.
  const pendingTurnMetaRefs = useRef<Record<string, Record<string, { latency_ms: number; tool_calls: string[] }>>>({});
  // setTimeout ids scheduled to reveal sentence text in sync with its audio's
  // playback start — cleared whenever playback is torn down (barge-in,
  // interrupt, relaunch) so text doesn't pop in after the audio it belongs
  // to has already been silenced.
  const pendingRevealTimeoutsRefs = useRef<Record<string, ReturnType<typeof setTimeout>[]>>({});
  // The turn_id this session should currently be playing audio for. Set on
  // every "turn_start"; forced to a value no real turn_id can match the
  // instant we locally decide to cancel playback (interrupt button, or
  // "barge_in"). "audio_chunk" only enqueues if its turn_id matches this —
  // a canceled turn's TTS task can still have chunks in flight after the
  // *next* turn's turn_start already arrived (interrupt only waits ~2s for
  // the old task to wind down before starting the next one), so comparing
  // by identity is the only safe way to drop stale audio; relying on
  // arrival order (e.g. a plain "ignore until next turn_start" boolean)
  // breaks exactly in that race.
  const currentTurnIdRef = useRef<Record<string, string>>({});

  // Barge-in mic monitor — a separate always-on mic tap (independent of the
  // manual push-to-talk recorder in PromptInput) that streams raw 16kHz PCM
  // to the backend's VAD for the whole time a session is open.
  const micMonitorRefs = useRef<Record<string, {
    stream: MediaStream; context: AudioContext;
    source: MediaStreamAudioSourceNode; processor: ScriptProcessorNode;
  } | null>>({});
  const manualRecordingRefs = useRef<Record<string, boolean>>({});  // true while PromptInput's own recorder is active
  const listeningEnabledRef = useRef<Record<string, boolean>>({});  // gates mic_frame sending; read fresh inside onaudioprocess

  // ── helpers scoped to a session id ──────────────────────────────────────

  const updateSession = useCallback((id: string, patch: Partial<SessionEntry>) => {
    setSessions((prev) => prev.map((s) => s.id === id ? { ...s, ...patch } : s));
  }, []);

  const getAudioCtx = useCallback((id: string) => {
    if (!audioCtxRefs.current[id]) {
      audioCtxRefs.current[id] = new AudioContext({ sampleRate: 24000 });
    }
    return audioCtxRefs.current[id]!;
  }, []);

  const stopAudio = useCallback((id: string) => {
    const ctx = audioCtxRefs.current[id];
    if (ctx) { ctx.close().catch(() => {}); audioCtxRefs.current[id] = null; }
    nextPlayTimeRefs.current[id] = 0;
    (pendingRevealTimeoutsRefs.current[id] ?? []).forEach(clearTimeout);
    pendingRevealTimeoutsRefs.current[id] = [];
  }, []);

  // onScheduledStart, if given, fires right as this buffer's audio actually
  // starts playing (per the Web Audio scheduling below) rather than when
  // this function is called — chunks are often scheduled ahead of when they
  // audibly play, since synthesis can outrun playback.
  const enqueueAudio = useCallback((id: string, pcmBytes: Uint8Array, onScheduledStart?: () => void) => {
    const ctx = getAudioCtx(id);
    const floats = new Float32Array(pcmBytes.buffer as ArrayBuffer, pcmBytes.byteOffset, pcmBytes.byteLength / 4);
    const buf = ctx.createBuffer(1, floats.length, 24000);
    buf.copyToChannel(floats, 0);
    const now = ctx.currentTime;
    if ((nextPlayTimeRefs.current[id] ?? 0) < now) nextPlayTimeRefs.current[id] = now;
    const startAt = nextPlayTimeRefs.current[id];
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    src.start(startAt);
    nextPlayTimeRefs.current[id] += buf.duration;
    if (onScheduledStart) {
      const delayMs = Math.max(0, (startAt - now) * 1000);
      const timeoutId = setTimeout(() => {
        pendingRevealTimeoutsRefs.current[id] = (pendingRevealTimeoutsRefs.current[id] ?? []).filter((t) => t !== timeoutId);
        onScheduledStart();
      }, delayMs);
      (pendingRevealTimeoutsRefs.current[id] ??= []).push(timeoutId);
    }
  }, [getAudioCtx]);

  // Reveals one sentence's text — called exactly when that sentence's audio
  // starts playing (see enqueueAudio's onScheduledStart), not when it was
  // generated or when its WS message arrived. Creates the bubble on the
  // first sentence of a turn, appends on subsequent ones.
  const revealChunkText = useCallback((sid: string, agentId: string, agentName: string, text: string) => {
    const perSession = activeMsgIdRefs.current[sid] ?? (activeMsgIdRefs.current[sid] = {});
    const existingId = perSession[agentId];

    if (!existingId) {
      const agent = agentMapRefs.current[sid]?.[agentId];
      const msgId = `msg-${++msgCounterRef.current}`;
      perSession[agentId] = msgId;
      const reason = pendingReasonRefs.current[sid] ?? "";
      pendingReasonRefs.current[sid] = "";
      const meta = pendingTurnMetaRefs.current[sid]?.[agentId];
      if (meta) delete pendingTurnMetaRefs.current[sid][agentId];
      setSessions((prev) => prev.map((s) =>
        s.id === sid
          ? { ...s, activeTools: [], awaitingReply: false, messages: [...s.messages, {
              id: msgId, agent_id: agentId, agent_name: agentName,
              color: agent?.color ?? "#6366f1", text, latency_ms: meta?.latency_ms ?? 0,
              routing_reason: reason, tool_calls: meta?.tool_calls ?? [],
            }] }
          : s
      ));
    } else {
      setSessions((prev) => prev.map((s) =>
        s.id === sid
          ? { ...s, messages: s.messages.map((m) =>
              m.id === existingId ? { ...m, text: `${m.text} ${text}` } : m
            ) }
          : s
      ));
    }
  }, []);

  const sendInterrupt = useCallback((id: string) => {
    stopAudio(id);
    currentTurnIdRef.current[id] = "__none__";   // no real turn_id will ever match this
    const ws = wsRefs.current[id];
    if (ws?.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "interrupt" }));
    }
  }, [stopAudio]);

  // ── manual dictation (PromptInput mic button): rolling-buffer partials ──

  const startDictation = useCallback((id: string) => {
    manualRecordingRefs.current[id] = true;   // redirect the shared mic tap here
    sendInterrupt(id);                         // interrupt any playing audio
    updateSession(id, { micState: "listening", liveTranscript: "" });
    const ws = wsRefs.current[id];
    if (ws?.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "dictation_start" }));
    }
  }, [sendInterrupt, updateSession]);

  const stopDictation = useCallback((id: string) => {
    updateSession(id, { micState: "transcribing" });
    const ws = wsRefs.current[id];
    if (ws?.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "dictation_stop" }));
    }
  }, [updateSession]);

  const toggleListening = useCallback((id: string) => {
    const next = !(listeningEnabledRef.current[id] ?? false);
    listeningEnabledRef.current[id] = next;
    updateSession(id, { listeningEnabled: next });
  }, [updateSession]);

  // ── barge-in mic monitor: continuous 16kHz PCM -> backend VAD ────────────

  const stopMicMonitor = useCallback((id: string) => {
    const m = micMonitorRefs.current[id];
    if (!m) return;
    try { m.processor.disconnect(); m.source.disconnect(); } catch { /* already torn down */ }
    m.stream.getTracks().forEach((t) => t.stop());
    m.context.close().catch(() => {});
    micMonitorRefs.current[id] = null;
  }, []);

  const startMicMonitor = useCallback(async (id: string) => {
    if (micMonitorRefs.current[id]) return;   // already running
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
      });
      const context = new AudioContext();
      const source = context.createMediaStreamSource(stream);
      // ScriptProcessorNode is deprecated but needs no separate worklet module to
      // load — the simpler, more reliable choice for a demo on a 2-day clock.
      const processor = context.createScriptProcessor(2048, 1, 1);

      processor.onaudioprocess = (e) => {
        const ws = wsRefs.current[id];
        if (!ws || ws.readyState !== WebSocket.OPEN) return;
        const input = e.inputBuffer.getChannelData(0);
        const down = downsampleTo16k(input, context.sampleRate);
        const audio = encodeBase64Float32(down);
        // Manual push-to-talk owns the mic right now: route the same tap into
        // the rolling-buffer dictation path instead of the barge-in VAD path.
        const type = manualRecordingRefs.current[id] ? "dictation_frame" : "mic_frame";
        // "Stop listening" only gates the hands-free/barge-in path — dictation
        // (an explicit user action) keeps working even while this is off.
        if (type === "mic_frame" && listeningEnabledRef.current[id] === false) return;
        ws.send(JSON.stringify({ type, audio }));
      };

      source.connect(processor);
      processor.connect(context.destination);   // silent (we never write to outputBuffer) but keeps processing alive
      micMonitorRefs.current[id] = { stream, context, source, processor };
    } catch (e) {
      console.warn("Barge-in mic monitor unavailable (mic permission denied?):", e);
    }
  }, []);

  // ── launch a session (POST /session/start + open WS) ────────────────────

  const launchSession = useCallback(async (session: SessionEntry) => {
    updateSession(session.id, { state: "starting", error: "" });

    // tear down any existing WS for this session
    const existing = wsRefs.current[session.id];
    if (existing) { existing.onmessage = null; existing.close(); }
    stopAudio(session.id);
    stopMicMonitor(session.id);
    pendingReasonRefs.current[session.id] = "";
    activeMsgIdRefs.current[session.id] = {};
    pendingTurnMetaRefs.current[session.id] = {};
    currentTurnIdRef.current[session.id] = "__none__";
    listeningEnabledRef.current[session.id] = false;   // matches the "starts stopped" default in makeSession

    try {
      const res = await fetch(`${API}/session/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          agents: session.agentDefs, session_name: session.name,
          vocab: session.vocab, stt_backend: session.sttBackend,
          llm_backend: session.llmBackend,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();

      const agentMap: Record<string, Agent> = {};
      const agents: Agent[] = data.agents.map((a: Agent) => ({
        ...a, ttfa_ms: 0, model_load_ms: 0,
      }));
      agents.forEach((a) => { agentMap[a.agent_id] = a; });
      agentMapRefs.current[session.id] = agentMap;

      updateSession(session.id, {
        agents, backendId: data.session_id, sttBackend: data.stt_backend,
        llmBackend: data.llm_backend, exaVocab: data.exa_vocab ?? [],
      });

      const ws = new WebSocket(`ws://localhost:8000/session/${data.session_id}/stream`);
      wsRefs.current[session.id] = ws;

      ws.onopen = () => {
        updateSession(session.id, { state: "ready" });
        startMicMonitor(session.id);   // begin continuous barge-in listening for this session
      };

      ws.onmessage = (evt) => {
        const msg = JSON.parse(evt.data);
        const sid = session.id;

        // Onset-first stop: speech onset was detected mid-playback but the barge-in
        // isn't confirmed yet. Suspend the context to silence the agent *instantly*
        // (well before the confirmation window elapses); it either gets closed
        // ("barge_in") or resumed ("audio_resume") shortly after.
        if (msg.type === "audio_pause") {
          audioCtxRefs.current[sid]?.suspend().catch(() => {});
        }

        if (msg.type === "audio_resume") {
          audioCtxRefs.current[sid]?.resume().catch(() => {});
        }

        if (msg.type === "barge_in") {
          console.log(`[barge-in] detected — stopping playback for session ${sid}`);
          stopAudio(sid);   // full teardown: closes the (already-suspended) context
          currentTurnIdRef.current[sid] = "__none__";   // stale-chunk gate (turn_id) drops any in-flight audio
          sendingRef.current[sid] = false;
          updateSession(sid, { activeAgentId: null, state: "thinking", awaitingReply: false });
        }

        if (msg.type === "partial_transcript") {
          updateSession(sid, { liveTranscript: msg.text });
        }

        if (msg.type === "dictation_result") {
          manualRecordingRefs.current[sid] = false;   // resume barge-in mic monitoring
          updateSession(sid, { micState: "idle", liveTranscript: "" });
          if (msg.text && msg.text.trim()) sendPrompt(sid, msg.text.trim());
        }

        if (msg.type === "user_transcript") {
          const msgId = `msg-${++msgCounterRef.current}`;
          setSessions((prev) => prev.map((s) =>
            s.id === sid
              ? { ...s, liveTranscript: "", messages: [...s.messages, {
                  id: msgId, agent_id: "user", agent_name: "You",
                  color: "#6b7280", text: msg.text, latency_ms: 0, routing_reason: "", isUser: true,
                }]}
              : s
          ));
        }

        if (msg.type === "routing") {
          pendingReasonRefs.current[sid] = msg.reason;
          updateSession(sid, { state: "thinking", activeTools: [], awaitingReply: true });
        }

        if (msg.type === "turn_start") {
          if (activeMsgIdRefs.current[sid]) delete activeMsgIdRefs.current[sid][msg.agent_id];
          if (pendingTurnMetaRefs.current[sid]) delete pendingTurnMetaRefs.current[sid][msg.agent_id];
          currentTurnIdRef.current[sid] = msg.turn_id;   // only this turn's audio_chunk will be accepted now
          updateSession(sid, { activeAgentId: msg.agent_id, state: "speaking" });
        }

        if (msg.type === "tool_call") {
          setSessions((prev) => prev.map((s) =>
            s.id === sid ? { ...s, activeTools: [...s.activeTools, msg.tool_name] } : s
          ));
        }

        if (msg.type === "turn_text") {
          // Latency/tool badges for the turn — text display itself is driven
          // by "audio_chunk" (revealed in sync with playback), so this never
          // touches .text. If the bubble doesn't exist yet (audio for the
          // first sentence hasn't started), stash the metadata for
          // revealChunkText to pick up once it does.
          const existingId = activeMsgIdRefs.current[sid]?.[msg.agent_id];
          if (existingId) {
            setSessions((prev) => prev.map((s) =>
              s.id === sid
                ? { ...s, messages: s.messages.map((m) =>
                    m.id === existingId
                      ? { ...m, latency_ms: msg.latency_ms, tool_calls: msg.tool_calls ?? [] }
                      : m
                  ) }
                : s
            ));
          } else {
            const bucket = pendingTurnMetaRefs.current[sid] ?? (pendingTurnMetaRefs.current[sid] = {});
            bucket[msg.agent_id] = { latency_ms: msg.latency_ms, tool_calls: msg.tool_calls ?? [] };
          }
        }

        if (msg.type === "audio_chunk") {
          if (msg.turn_id !== currentTurnIdRef.current[sid]) {
            // Belongs to a turn that isn't the one we're currently supposed
            // to be playing — either we already canceled it locally
            // (interrupt/barge-in), or it's a stale chunk from a turn the
            // *next* one has already superseded. The server can have chunks
            // like this in flight regardless of arrival order (interrupt only
            // waits ~2s for the old TTS task to wind down before starting the
            // next turn), so identity, not order, is what's checked here.
            // Drop silently rather than let enqueueAudio lazily recreate the
            // AudioContext and play a turn that's supposed to be dead.
            return;
          }
          if (msg.ttfa_ms > 0) {
            setSessions((prev) => prev.map((s) =>
              s.id === sid
                ? { ...s, agents: s.agents.map((a) => a.agent_id === msg.agent_id
                    ? { ...a, ttfa_ms: msg.ttfa_ms, model_load_ms: msg.model_load_ms ?? 0 }
                    : a) }
                : s
            ));
          }
          const raw = atob(msg.audio);
          const bytes = new Uint8Array(raw.length);
          for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
          // "text" is only set on the first audio piece of a new sentence —
          // reveal it right as that piece's scheduled playback begins.
          const chunkText = msg.text as string;
          enqueueAudio(sid, bytes, chunkText
            ? () => revealChunkText(sid, msg.agent_id, msg.agent_name, chunkText)
            : undefined);
        }

        if (msg.type === "vocab_updated") {
          // Was previously dropped entirely — the server has always sent this
          // ack, but nothing here ever read it, so the Exa-discovered terms
          // (and, on a live edit, the just-applied bias) never reached the UI.
          updateSession(sid, { exaVocab: msg.exa_vocab ?? [] });
        }

        if (msg.type === "audio_end") {
          sendingRef.current[sid] = false;
          updateSession(sid, { activeAgentId: null, state: "ready" });

          // Attach the completed mic/vad/stt/llm/tts trace to this turn's
          // bubble — same activeMsgIdRefs lookup turn_text uses above. Only
          // non-empty traces (an upstream turn had at least one span) are
          // worth rendering.
          const traceMsg = msg.trace as Trace | undefined;
          if (traceMsg && traceMsg.spans?.length > 0) {
            const existingId = activeMsgIdRefs.current[sid]?.[msg.agent_id];
            if (existingId) {
              setSessions((prev) => prev.map((s) =>
                s.id === sid
                  ? { ...s, messages: s.messages.map((m) =>
                      m.id === existingId ? { ...m, trace: traceMsg } : m
                    ) }
                  : s
              ));
            }
          }
        }

        if (msg.type === "interrupted") {
          sendingRef.current[sid] = false;
          updateSession(sid, { activeAgentId: null, state: "ready", activeTools: [], awaitingReply: false });
        }

        if (msg.type === "no_match") {
          sendingRef.current[sid] = false;
          updateSession(sid, { state: "ready", activeTools: [], awaitingReply: false });
        }

        if (msg.type === "error") {
          sendingRef.current[sid] = false;
          updateSession(sid, { error: msg.message, state: "error", awaitingReply: false });
        }
      };

      ws.onerror = () => {
        stopMicMonitor(session.id);
        updateSession(session.id, {
          error: "WebSocket connection failed. Is the server running?",
          state: "error",
        });
      };

      ws.onclose = () => stopMicMonitor(session.id);

    } catch (e: unknown) {
      updateSession(session.id, {
        error: e instanceof Error ? e.message : "Unknown error",
        state: "error",
      });
    }
  }, [updateSession, stopAudio, enqueueAudio, startMicMonitor, stopMicMonitor]);

  // ── creation flow ────────────────────────────────────────────────────────

  const handleCreate = useCallback(async (sessionName: string, agentDefs: AgentDef[], vocab: string) => {
    const session = makeSession(sessionName || agentDefs[0]?.name || "Session", agentDefs, vocab);
    setSessions((prev) => [...prev, session]);
    setActiveId(session.id);
    setCreating(false);
    await launchSession(session);
  }, [launchSession]);

  // ── per-session actions ──────────────────────────────────────────────────

  const changeVoice = useCallback((sessionId: string, agentId: string, voice: string) => {
    setSessions((prev) => prev.map((s) =>
      s.id === sessionId
        ? { ...s, agents: s.agents.map((a) => a.agent_id === agentId ? { ...a, voice_id: voice } : a) }
        : s
    ));
    const ws = wsRefs.current[sessionId];
    if (ws?.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "set_voice", agent_id: agentId, voice }));
    }
  }, []);

  const changeModel = useCallback((sessionId: string, agentId: string, modelId: string) => {
    // Reset metrics when model changes; backend will send new cold-load time
    setSessions((prev) => prev.map((s) =>
      s.id === sessionId
        ? { ...s, agents: s.agents.map((a) =>
            a.agent_id === agentId ? { ...a, model_id: modelId, ttfa_ms: 0, model_load_ms: 0 } : a
          )}
        : s
    ));
    const ws = wsRefs.current[sessionId];
    if (ws?.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "set_model", agent_id: agentId, model_id: modelId }));
    }
  }, []);

  const changeVocab = useCallback((sessionId: string, vocab: string) => {
    setSessions((prev) => prev.map((s) => s.id === sessionId ? { ...s, vocab } : s));
    const ws = wsRefs.current[sessionId];
    if (ws?.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "set_vocab", vocab }));
    }
  }, []);

  const changeSttBackend = useCallback((sessionId: string, backend: string) => {
    setSessions((prev) => prev.map((s) => s.id === sessionId ? { ...s, sttBackend: backend } : s));
    const ws = wsRefs.current[sessionId];
    if (ws?.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "set_stt_backend", backend }));
    }
  }, []);

  const changeLlmBackend = useCallback((sessionId: string, backend: string) => {
    setSessions((prev) => prev.map((s) => s.id === sessionId ? { ...s, llmBackend: backend } : s));
    const ws = wsRefs.current[sessionId];
    if (ws?.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "set_llm_backend", backend }));
    }
  }, []);

  const sendPrompt = useCallback((sessionId: string, text: string) => {
    const ws = wsRefs.current[sessionId];
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    if (sendingRef.current[sessionId]) return;  // drop duplicate within same turn
    sendingRef.current[sessionId] = true;
    const msgId = `msg-${++msgCounterRef.current}`;
    setSessions((prev) => prev.map((s) =>
      s.id === sessionId
        ? { ...s, state: "thinking", error: "", activeTools: [], awaitingReply: true, messages: [...s.messages, {
            id: msgId, agent_id: "user", agent_name: "You",
            color: "#6b7280", text, latency_ms: 0, routing_reason: "", isUser: true,
          }]}
        : s
    ));
    ws.send(JSON.stringify({ type: "prompt", text }));
  }, []);

  // ── derived ──────────────────────────────────────────────────────────────

  const active = sessions.find((s) => s.id === activeId) ?? null;
  const isReady = active?.state === "ready";

  return (
    <div className="flex h-screen bg-gray-950 text-gray-100 overflow-hidden">
      <Sidebar
        sessions={sessions}
        activeId={activeId}
        onSelect={(id) => { setActiveId(id); setCreating(false); }}
        onNew={() => { setCreating(true); setActiveId(null); }}
      />

      {/* Main panel */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top bar */}
        <header className="shrink-0 border-b border-gray-800 px-6 py-3 flex items-center justify-between">
          <div>
            {active ? (
              <>
                <h1 className="text-base font-semibold tracking-tight">{active.name}</h1>
                <p className="text-xs text-gray-500">{active.agents.length} agent{active.agents.length !== 1 ? "s" : ""}</p>
              </>
            ) : (
              <h1 className="text-base font-semibold tracking-tight text-gray-500">
                {creating ? "New session" : "LocalVox"}
              </h1>
            )}
          </div>
          {/* Only connection-level states here — "thinking"/"speaking" activity
              shows inline in the message feed, right where the reply lands. */}
          {active && !["thinking", "speaking"].includes(active.state) && (
            <StatusBar state={active.state} />
          )}
        </header>

        {/* Body */}
        {creating && (
          <div className="flex-1 flex items-start justify-center pt-16 px-8 overflow-y-auto">
            <div className="w-full max-w-2xl">
              <p className="text-xs font-medium text-gray-500 uppercase tracking-wider mb-3">
                Define your agents
              </p>
              <SessionInput onSubmit={handleCreate} disabled={creating && sessions.some(s => s.state === "starting")} />
            </div>
          </div>
        )}

        {!creating && !active && (
          <div className="flex-1 flex flex-col items-center justify-center gap-4 text-center px-8">
            <div className="w-12 h-12 rounded-2xl bg-gray-800 flex items-center justify-center">
              <AgentIcon />
            </div>
            <div>
              <p className="text-sm font-medium text-gray-300">No session selected</p>
              <p className="text-xs text-gray-600 mt-1">Create a session to spin up your agents.</p>
            </div>
            <button
              onClick={() => setCreating(true)}
              className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold transition-colors"
            >
              New session
            </button>
          </div>
        )}

        {active && (
          <>
            {/* Agent cards */}
            {active.agents.length > 0 && (
              <div className="shrink-0 px-6 py-4 border-b border-gray-800 flex flex-col gap-3">
                <div className="flex flex-wrap gap-3">
                  {active.agents.map((a) => (
                    <AgentCard
                      key={a.agent_id}
                      agent={a}
                      isActive={active.activeAgentId === a.agent_id}
                      models={models}
                      onVoiceChange={(agentId, voice) => changeVoice(active.id, agentId, voice)}
                      onModelChange={(agentId, modelId) => changeModel(active.id, agentId, modelId)}
                    />
                  ))}
                </div>
                <ToolsBar tools={tools} />
                <KeywordEditor value={active.vocab} exaVocab={active.exaVocab} onChange={(v) => changeVocab(active.id, v)} />
              </div>
            )}

            {active.error && (
              <div className="mx-6 mt-4 px-4 py-3 bg-red-950 border border-red-800 rounded-lg text-red-300 text-sm shrink-0">
                {active.error}
              </div>
            )}

            {active.state === "starting" && (
              <div className="px-6 py-4 text-xs text-gray-500 shrink-0">Starting session…</div>
            )}

            {/* Messages */}
            <div className="flex-1 overflow-hidden">
              <MessageFeed
                messages={active.messages}
                pendingAgent={
                  active.awaitingReply
                    ? active.agents.find((a) => a.agent_id === active.activeAgentId) ?? null
                    : null
                }
                activeTools={active.activeTools}
              />
            </div>

            {/* Prompt */}
            {(isReady || active.state === "thinking" || active.state === "speaking") && (
              <div className="shrink-0 border-t border-gray-800 px-6 py-4 space-y-2">
                <div className="flex justify-end gap-2">
                  <LlmBackendSelector
                    value={active.llmBackend}
                    options={llmBackends}
                    onChange={(backend) => changeLlmBackend(active.id, backend)}
                  />
                  <SttBackendSelector
                    value={active.sttBackend}
                    options={sttBackends}
                    onChange={(backend) => changeSttBackend(active.id, backend)}
                  />
                </div>
                <PromptInput
                  onSubmit={(text) => sendPrompt(active.id, text)}
                  micState={active.micState}
                  liveTranscript={active.liveTranscript}
                  onStartDictation={() => startDictation(active.id)}
                  onStopDictation={() => stopDictation(active.id)}
                  listeningEnabled={active.listeningEnabled}
                  onToggleListening={() => toggleListening(active.id)}
                  disabled={!isReady}
                />
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}

function downsampleTo16k(input: Float32Array, inputRate: number, targetRate = 16000): Float32Array {
  if (inputRate === targetRate) return input;
  const ratio = inputRate / targetRate;
  const outLength = Math.floor(input.length / ratio);
  const out = new Float32Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const srcIdx = i * ratio;
    const i0 = Math.floor(srcIdx);
    const i1 = Math.min(i0 + 1, input.length - 1);
    const frac = srcIdx - i0;
    out[i] = input[i0] * (1 - frac) + input[i1] * frac;
  }
  return out;
}

function encodeBase64Float32(data: Float32Array): string {
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  let binary = "";
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

function AgentIcon() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#6366f1" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
      <circle cx="12" cy="8" r="4" />
      <path d="M4 20c0-4 3.6-7 8-7s8 3 8 7" />
    </svg>
  );
}

// Live ASR keyword editor — edits the session's vocab bias mid-conversation.
// Debounced so we don't fire a set_vocab per keystroke; takes effect on the
// next utterance (backend reads session.vocab_bias live).
function KeywordEditor({ value, exaVocab, onChange }: { value: string; exaVocab: string[]; onChange: (v: string) => void }) {
  const [text, setText] = useState(value);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => { setText(value); }, [value]);
  const handle = (v: string) => {
    setText(v);
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(() => onChange(v), 500);
  };
  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-center gap-2">
        <span className="text-[11px] font-medium text-gray-500 uppercase tracking-wider shrink-0">Keywords</span>
        <input
          type="text"
          value={text}
          onChange={(e) => handle(e.target.value)}
          placeholder="Add important words live — comma-separated (applies to the next utterance)"
          className="flex-1 bg-gray-900 border border-gray-700 focus:border-indigo-500/60 rounded-lg px-3 py-1.5 text-xs text-gray-100 placeholder-gray-600 focus:outline-none transition-colors"
        />
      </div>
      {exaVocab.length > 0 && (
        <div className="flex items-center gap-2">
          <span className="text-[11px] font-medium text-gray-600 uppercase tracking-wider shrink-0">Found</span>
          <div className="flex flex-wrap gap-1.5">
            {exaVocab.map((term) => (
              <span
                key={term}
                className="text-[10px] px-1.5 py-0.5 rounded bg-indigo-500/10 border border-indigo-500/30 text-indigo-300 font-mono"
              >
                {term}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

// LLM backend toggle — session-level, same shape as SttBackendSelector below.
// Options come from GET /llm_backends, never hardcoded here, for the same
// staleness reason.
function LlmBackendSelector({ value, options, onChange }:
    { value: string; options: LlmBackendInfo[]; onChange: (backend: string) => void }) {
  if (options.length === 0) return null;
  return (
    <div className="flex items-center gap-2 shrink-0">
      <span className="text-[11px] font-medium text-gray-500 uppercase tracking-wider">LLM</span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        title="LLM reasoning backend for this session"
        className="text-xs bg-gray-900 border border-gray-700 focus:border-indigo-500/60 rounded-lg px-2 py-1.5 text-gray-100 focus:outline-none transition-colors cursor-pointer"
      >
        {options.map((o) => (
          <option key={o.id} value={o.id} disabled={!o.available} title={o.description}>
            {o.label}{!o.available ? " (unavailable)" : ""}
          </option>
        ))}
      </select>
    </div>
  );
}

// STT backend toggle — session-level (one recognizer per session, shared by
// every agent), unlike TTS model which is picked per-agent. Options come from
// GET /stt_backends, never hardcoded here — see ModelInfo's comment in
// AgentCard.tsx for why a hardcoded copy is the wrong pattern (it silently
// goes stale the moment a new backend is added server-side). Switching takes
// effect on the very next utterance; no restart needed.
function SttBackendSelector({ value, options, onChange }:
    { value: string; options: SttBackendInfo[]; onChange: (backend: string) => void }) {
  if (options.length === 0) return null;
  return (
    <div className="flex items-center gap-2 shrink-0">
      <span className="text-[11px] font-medium text-gray-500 uppercase tracking-wider">STT</span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        title="Speech-to-text backend for this session"
        className="text-xs bg-gray-900 border border-gray-700 focus:border-indigo-500/60 rounded-lg px-2 py-1.5 text-gray-100 focus:outline-none transition-colors cursor-pointer"
      >
        {options.map((o) => (
          <option key={o.id} value={o.id} disabled={!o.available} title={o.description}>
            {o.label}{!o.available ? " (unavailable)" : ""}
          </option>
        ))}
      </select>
    </div>
  );
}
