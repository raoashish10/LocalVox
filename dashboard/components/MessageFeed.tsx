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
      {messages.map((msg, i) => (
        <div key={i} className="flex gap-3 items-start animate-in fade-in slide-in-from-bottom-2 duration-300">
          {/* Avatar */}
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
              <span className="text-xs text-gray-600">Turn {msg.turn}</span>
              {msg.latency_ms > 0 && (
                <span className="text-xs text-gray-700">{msg.latency_ms.toFixed(0)}ms</span>
              )}
            </div>
            <div
              className="text-sm text-gray-200 leading-relaxed px-4 py-3 rounded-2xl rounded-tl-sm"
              style={{ backgroundColor: `${msg.color}18`, border: `1px solid ${msg.color}30` }}
            >
              {msg.text}
            </div>
          </div>
        </div>
      ))}
      <div ref={bottomRef} />
    </div>
  );
}
