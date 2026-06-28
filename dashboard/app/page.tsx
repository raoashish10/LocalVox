"use client";

import { useState, useRef, useCallback } from "react";
import AgentCard from "@/components/AgentCard";
import MessageFeed from "@/components/MessageFeed";
import SessionInput from "@/components/SessionInput";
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
  agent_id: string;
  agent_name: string;
  color: string;
  turn: number;
  text: string;
  latency_ms: number;
};

type SessionState = "idle" | "starting" | "running" | "done" | "error";

const API = "http://localhost:8000";

export default function Home() {
  const [sessionState, setSessionState] = useState<SessionState>("idle");
  const [agents, setAgents] = useState<Agent[]>([]);
  const [topic, setTopic] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [activeAgentId, setActiveAgentId] = useState<string | null>(null);
  const [activeTurn, setActiveTurn] = useState<number>(0);
  const [error, setError] = useState("");

  const agentMapRef = useRef<Record<string, Agent>>({});
  const audioCtxRef = useRef<AudioContext | null>(null);
  const nextPlayTimeRef = useRef(0);

  const getAudioCtx = useCallback(() => {
    if (!audioCtxRef.current) {
      audioCtxRef.current = new AudioContext({ sampleRate: 44100 });
    }
    return audioCtxRef.current;
  }, []);

  const enqueueAudio = useCallback((pcmBytes: Uint8Array) => {
    const ctx = getAudioCtx();
    const floats = new Float32Array(pcmBytes.buffer as ArrayBuffer, pcmBytes.byteOffset, pcmBytes.byteLength / 4);
    const buf = ctx.createBuffer(1, floats.length, ctx.sampleRate);
    buf.copyToChannel(floats, 0);

    const now = ctx.currentTime;
    if (nextPlayTimeRef.current < now) nextPlayTimeRef.current = now;

    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    src.start(nextPlayTimeRef.current);
    nextPlayTimeRef.current += buf.duration;
  }, [getAudioCtx]);

  const startSession = useCallback(async (userText: string) => {
    setSessionState("starting");
    setAgents([]);
    setMessages([]);
    setTopic("");
    setError("");
    setActiveTurn(0);
    setActiveAgentId(null);
    nextPlayTimeRef.current = 0;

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
      setTopic(data.topic);
      setSessionState("running");

      const ws = new WebSocket(`ws://localhost:8000/session/${data.session_id}/stream`);

      ws.onmessage = (evt) => {
        const msg = JSON.parse(evt.data);

        if (msg.type === "turn_start") {
          setActiveAgentId(msg.agent_id);
          setActiveTurn(msg.turn);
        }

        if (msg.type === "turn_text") {
          const agent = agentMapRef.current[msg.agent_id];
          setMessages((prev) => [...prev, {
            agent_id: msg.agent_id,
            agent_name: msg.agent_name,
            color: agent?.color ?? "#6366f1",
            turn: msg.turn,
            text: msg.text,
            latency_ms: msg.latency_ms,
          }]);
        }

        if (msg.type === "audio_chunk") {
          const raw = atob(msg.audio);
          const bytes = new Uint8Array(raw.length);
          for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
          enqueueAudio(bytes);
        }

        if (msg.type === "audio_end") {
          setActiveAgentId(null);
        }

        if (msg.type === "session_end") {
          setSessionState("done");
          setActiveAgentId(null);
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

  return (
    <main className="min-h-screen bg-gray-950 text-gray-100 flex flex-col">
      <header className="border-b border-gray-800 px-6 py-4 flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Voice Agent Platform</h1>
          <p className="text-xs text-gray-500 mt-0.5">Spin up agents. Let them talk.</p>
        </div>
        <StatusBar state={sessionState} topic={topic} activeTurn={activeTurn} />
      </header>

      <div className="px-6 py-5 border-b border-gray-800">
        <SessionInput
          onSubmit={startSession}
          disabled={sessionState === "running" || sessionState === "starting"}
        />
      </div>

      {error && (
        <div className="mx-6 mt-4 px-4 py-3 bg-red-950 border border-red-800 rounded-lg text-red-300 text-sm">
          {error}
        </div>
      )}

      {agents.length > 0 && (
        <div className="px-6 py-5 border-b border-gray-800">
          <p className="text-xs font-medium text-gray-500 uppercase tracking-wider mb-3">
            Active Agents
          </p>
          <div className="flex flex-wrap gap-3">
            {agents.map((a) => (
              <AgentCard
                key={a.agent_id}
                agent={a}
                isActive={activeAgentId === a.agent_id}
              />
            ))}
          </div>
        </div>
      )}

      <div className="flex-1 overflow-hidden">
        <MessageFeed messages={messages} />
      </div>
    </main>
  );
}
