"use client";

import { useEffect, useRef } from "react";
import { Message } from "@/app/page";

type Props = {
  messages: Message[];
};

export default function MessageFeed({ messages }: Props) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  if (messages.length === 0) {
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
      <div ref={bottomRef} />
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
      </div>
    </div>
  );
}
