"use client";

import { useState, useRef, useCallback } from "react";
import AgentCard from "@/components/AgentCard";
import MessageFeed from "@/components/MessageFeed";
import SessionInput from "@/components/SessionInput";
import PromptInput from "@/components/PromptInput";
import StatusBar from "@/components/StatusBar";

export type Agent = {
  agent_id: string;
  name: string;
  persona: string;
  voice_id: string;
  voice_label: string;
  color: string;
};

export type Message = {
  id: string;
  agent_id: string;
  agent_name: string;
  color: string;
  text: string;
  latency_ms: number;
  routing_reason: string;
  isUser?: boolean;
};

type SessionState = "idle" | "starting" | "ready" | "thinking" | "speaking" | "error";

const API = "http://localhost:8000";

export default function Home() {
  const [sessionState, setSessionState] = useState<SessionState>("idle");
  const [agents, setAgents] = useState<Agent[]>([]);
  const [messages, setMessages] = useState<Message[]>([]);
  const [activeAgentId, setActiveAgentId] = useState<string | null>(null);
  const [error, setError] = useState("");

  const agentMapRef = useRef<Record<string, Agent>>({});
  const wsRef = useRef<WebSocket | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const nextPlayTimeRef = useRef(0);
  const msgCounterRef = useRef(0);
  const pendingReasonRef = useRef("");
  const pendingMsgRef = useRef<Record<string, Message>>({});  // buffered until first audio chunk

  const getAudioCtx = useCallback(() => {
    if (!audioCtxRef.current) {
      audioCtxRef.current = new AudioContext({ sampleRate: 24000 });
    }
    return audioCtxRef.current;
  }, []);

  const stopAudio = useCallback(() => {
    // Close current AudioContext to immediately silence all scheduled audio
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    nextPlayTimeRef.current = 0;
  }, []);

  const enqueueAudio = useCallback((pcmBytes: Uint8Array) => {
    // PCM float32 streaming — schedule each chunk to play after the previous
    const ctx = getAudioCtx();
    const floats = new Float32Array(pcmBytes.buffer as ArrayBuffer, pcmBytes.byteOffset, pcmBytes.byteLength / 4);
    const buf = ctx.createBuffer(1, floats.length, 24000);
    buf.copyToChannel(floats, 0);
    const now = ctx.currentTime;
    if (nextPlayTimeRef.current < now) nextPlayTimeRef.current = now;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    src.start(nextPlayTimeRef.current);
    nextPlayTimeRef.current += buf.duration;
  }, [getAudioCtx]);

  const sendInterrupt = useCallback(() => {
    stopAudio();
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "interrupt" }));
    }
  }, [stopAudio]);

  const startSession = useCallback(async (userText: string) => {
    setSessionState("starting");
    setAgents([]);
    setMessages([]);
    setError("");
    setActiveAgentId(null);
    if (wsRef.current) {
      wsRef.current.onmessage = null;  // prevent old handler firing
      wsRef.current.close();
      wsRef.current = null;
    }
    stopAudio();
    pendingReasonRef.current = "";
    pendingMsgRef.current = {};

    try {
      const res = await fetch(`${API}/session/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: userText }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();

      const agentMap: Record<string, Agent> = {};
      data.agents.forEach((a: Agent) => { agentMap[a.agent_id] = a; });
      agentMapRef.current = agentMap;
      setAgents(data.agents);

      const ws = new WebSocket(`ws://localhost:8000/session/${data.session_id}/stream`);
      wsRef.current = ws;

      ws.onopen = () => setSessionState("ready");

      ws.onmessage = (evt) => {
        const msg = JSON.parse(evt.data);

        if (msg.type === "routing") {
          pendingReasonRef.current = msg.reason;
          setSessionState("thinking");
        }

        if (msg.type === "turn_start") {
          setActiveAgentId(msg.agent_id);
          setSessionState("speaking");
        }

        if (msg.type === "turn_text") {
          const agent = agentMapRef.current[msg.agent_id];
          const id = `msg-${++msgCounterRef.current}`;
          const reason = pendingReasonRef.current;
          pendingReasonRef.current = "";
          // Buffer — show only when first audio chunk arrives
          pendingMsgRef.current[msg.agent_id] = {
            id,
            agent_id: msg.agent_id,
            agent_name: msg.agent_name,
            color: agent?.color ?? "#6366f1",
            text: msg.text,
            latency_ms: msg.latency_ms,
            routing_reason: reason,
          };
        }

        if (msg.type === "audio_chunk") {
          // Flush buffered message on first chunk
          const buffered = pendingMsgRef.current[msg.agent_id];
          if (buffered) {
            setMessages((prev) => [...prev, buffered]);
            delete pendingMsgRef.current[msg.agent_id];
          }
          const raw = atob(msg.audio);
          const bytes = new Uint8Array(raw.length);
          for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
          enqueueAudio(bytes);
        }

        if (msg.type === "audio_end") {
          setActiveAgentId(null);
          setSessionState("ready");
        }

        if (msg.type === "interrupted") {
          setActiveAgentId(null);
          setSessionState("ready");
        }

        if (msg.type === "no_match") {
          setSessionState("ready");
        }

        if (msg.type === "error") {
          setError(msg.message);
          setSessionState("error");
        }
      };

      ws.onerror = () => {
        setError("WebSocket connection failed. Is the server running?");
        setSessionState("error");
      };

    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Unknown error");
      setSessionState("error");
    }
  }, [enqueueAudio]);

  const changeVoice = useCallback((agentId: string, voice: string) => {
    // Update local agent state for the dropdown to reflect immediately
    setAgents((prev) => prev.map((a) =>
      a.agent_id === agentId ? { ...a, voice_id: voice } : a
    ));
    // Notify backend — takes effect on next response
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "set_voice", agent_id: agentId, voice }));
    }
  }, []);

  const sendPrompt = useCallback((text: string) => {
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return;
    setSessionState("thinking");
    const id = `msg-${++msgCounterRef.current}`;
    setMessages((prev) => [...prev, {
      id,
      agent_id: "user",
      agent_name: "You",
      color: "#6b7280",
      text,
      latency_ms: 0,
      routing_reason: "",
      isUser: true,
    }]);
    wsRef.current.send(JSON.stringify({ type: "prompt", text }));
  }, []);

  const isReady = sessionState === "ready";

  return (
    <main className="min-h-screen bg-gray-950 text-gray-100 flex flex-col">
      <header className="border-b border-gray-800 px-6 py-4 flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Voice Agent Platform</h1>
          <p className="text-xs text-gray-500 mt-0.5">Spin up agents. Let them talk.</p>
        </div>
        <StatusBar state={sessionState} />
      </header>

      <div className="px-6 py-5 border-b border-gray-800">
        <p className="text-xs font-medium text-gray-500 uppercase tracking-wider mb-3">
          {agents.length > 0 ? "Agents" : "1 — Define your agents"}
        </p>
        {agents.length === 0 ? (
          <SessionInput onSubmit={startSession} disabled={sessionState === "starting"} />
        ) : (
          <div className="flex flex-wrap gap-3">
            {agents.map((a) => (
              <AgentCard key={a.agent_id} agent={a} isActive={activeAgentId === a.agent_id} onVoiceChange={changeVoice} />
            ))}
          </div>
        )}
      </div>

      {error && (
        <div className="mx-6 mt-4 px-4 py-3 bg-red-950 border border-red-800 rounded-lg text-red-300 text-sm">
          {error}
        </div>
      )}

      <div className="flex-1 overflow-hidden">
        <MessageFeed messages={messages} />
      </div>

      {(isReady || sessionState === "thinking" || sessionState === "speaking") && (
        <div className="border-t border-gray-800 px-6 py-4">
          <PromptInput onSubmit={sendPrompt} onInterrupt={sendInterrupt} disabled={!isReady} />
        </div>
      )}
    </main>
  );
}
