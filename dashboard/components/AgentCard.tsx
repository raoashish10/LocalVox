"use client";

import { Agent } from "@/app/page";

type Props = {
  agent: Agent;
  isActive: boolean;
};

export default function AgentCard({ agent, isActive }: Props) {
  return (
    <div
      className={`
        flex items-center gap-3 px-4 py-3 rounded-xl border transition-all duration-300
        ${isActive
          ? "border-opacity-60 shadow-lg scale-105"
          : "border-gray-800 bg-gray-900"
        }
      `}
      style={{
        borderColor: isActive ? agent.color : undefined,
        backgroundColor: isActive ? `${agent.color}15` : undefined,
        boxShadow: isActive ? `0 0 20px ${agent.color}30` : undefined,
      }}
    >
      {/* Avatar */}
      <div
        className="w-9 h-9 rounded-full flex items-center justify-center text-sm font-bold text-white shrink-0"
        style={{ backgroundColor: agent.color }}
      >
        {agent.name[0].toUpperCase()}
      </div>

      <div className="min-w-0">
        <div className="flex items-center gap-2">
          <span className="font-medium text-sm text-gray-100">{agent.name}</span>
          {isActive && (
            <span className="flex gap-0.5 items-center">
              {[0, 1, 2].map((i) => (
                <span
                  key={i}
                  className="w-1 h-1 rounded-full animate-bounce"
                  style={{ backgroundColor: agent.color, animationDelay: `${i * 0.15}s` }}
                />
              ))}
            </span>
          )}
        </div>
        <p className="text-xs text-gray-500 truncate max-w-[180px]">{agent.voice_label}</p>
      </div>
    </div>
  );
}
