"use client";

import { useEffect, useRef } from "react";
import { Message, Agent } from "@/app/page";
import { TOOL_ICONS } from "@/components/ToolsBar";
import TraceWaterfall from "@/components/TraceWaterfall";

const TOOL_LABELS: Record<string, string> = {
  web_search: "Searching the web",
  get_current_datetime: "Checking the time",
  calculator: "Calculating",
};

type Props = {
  messages: Message[];
  pendingAgent: Agent | null;   // set while waiting on a reply — renders a live typing/status bubble
  activeTools: string[];
};

export default function MessageFeed({ messages, pendingAgent, activeTools }: Props) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, pendingAgent, activeTools]);

  if (messages.length === 0 && !pendingAgent) {
    return (
      <div className="h-full flex items-center justify-center text-gray-600 text-sm">
        Conversation will appear here
      </div>
    );
  }

  return (
    <div className="h-full overflow-y-auto px-6 py-5 space-y-4">
      {messages.map((msg) =>
        msg.isUser ? (
          <UserMessage key={msg.id} msg={msg} />
        ) : (
          <AgentMessage key={msg.id} msg={msg} />
        )
      )}
      {pendingAgent && <PendingReply agent={pendingAgent} activeTools={activeTools} />}
      <div ref={bottomRef} />
    </div>
  );
}

function PendingReply({ agent, activeTools }: { agent: Agent; activeTools: string[] }) {
  return (
    <div className="flex gap-3 items-start animate-in fade-in duration-300">
      <div
        className="w-8 h-8 rounded-full flex items-center justify-center text-xs font-bold text-white shrink-0 mt-0.5"
        style={{ backgroundColor: agent.color }}
      >
        {agent.name[0].toUpperCase()}
      </div>

      <div className="flex-1 min-w-0">
        <div className="flex items-baseline gap-2 mb-1">
          <span className="text-sm font-medium" style={{ color: agent.color }}>
            {agent.name}
          </span>
        </div>

        {activeTools.length > 0 ? (
          <div className="flex flex-wrap gap-1.5">
            {activeTools.map((name, i) => (
              <span
                key={`${name}-${i}`}
                className="flex items-center gap-1.5 text-xs px-2.5 py-1 rounded-full bg-indigo-500/10 border border-indigo-500/30 text-indigo-300 animate-pulse"
              >
                <span>{TOOL_ICONS[name] ?? "🛠️"}</span>
                {TOOL_LABELS[name] ?? name}…
              </span>
            ))}
          </div>
        ) : (
          <div
            className="inline-flex items-center gap-1 px-4 py-3 rounded-2xl rounded-tl-sm"
            style={{ backgroundColor: `${agent.color}18`, border: `1px solid ${agent.color}30` }}
          >
            {[0, 1, 2].map((i) => (
              <span
                key={i}
                className="w-1.5 h-1.5 rounded-full animate-bounce"
                style={{ backgroundColor: agent.color, animationDelay: `${i * 0.15}s` }}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

function UserMessage({ msg }: { msg: Message }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[70%]">
        <p className="text-xs text-gray-600 text-right mb-1">You</p>
        <div className="bg-gray-800 border border-gray-700 text-gray-200 text-sm leading-relaxed px-4 py-3 rounded-2xl rounded-tr-sm">
          {msg.text}
        </div>
      </div>
    </div>
  );
}

function AgentMessage({ msg }: { msg: Message }) {
  return (
    <div className="flex gap-3 items-start animate-in fade-in duration-300">
      <div
        className="w-8 h-8 rounded-full flex items-center justify-center text-xs font-bold text-white shrink-0 mt-0.5"
        style={{ backgroundColor: msg.color }}
      >
        {msg.agent_name[0].toUpperCase()}
      </div>

      <div className="flex-1 min-w-0">
        <div className="flex items-baseline gap-2 mb-1">
          <span className="text-sm font-medium" style={{ color: msg.color }}>
            {msg.agent_name}
          </span>
          {msg.latency_ms > 0 && (
            <span className="text-xs text-gray-700">{msg.latency_ms.toFixed(0)}ms</span>
          )}
        </div>

        {msg.routing_reason && (
          <div
            className="mb-2 inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs border"
            style={{ borderColor: `${msg.color}40`, color: msg.color, backgroundColor: `${msg.color}10` }}
          >
            <span className="w-1.5 h-1.5 rounded-full" style={{ backgroundColor: msg.color }} />
            {msg.routing_reason}
          </div>
        )}

        {msg.tool_calls && msg.tool_calls.length > 0 && (
          <div className="mb-2 flex flex-wrap gap-1.5">
            {msg.tool_calls.map((name, i) => (
              <span
                key={`${name}-${i}`}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-mono border border-amber-700/40 text-amber-400 bg-amber-950/30"
              >
                🔧 {name}
              </span>
            ))}
          </div>
        )}

        <div
          className="text-sm text-gray-200 leading-relaxed px-4 py-3 rounded-2xl rounded-tl-sm"
          style={{ backgroundColor: `${msg.color}18`, border: `1px solid ${msg.color}30` }}
        >
          {msg.text}
        </div>

        {msg.trace && <TraceWaterfall trace={msg.trace} />}
      </div>
    </div>
  );
}
