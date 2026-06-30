"use client";

import { Agent } from "@/app/page";

export const KOKORO_VOICES = [
  { id: "af_heart",   label: "Heart",   desc: "Warm American female" },
  { id: "am_michael", label: "Michael", desc: "American male" },
  { id: "bf_emma",    label: "Emma",    desc: "British female" },
  { id: "bm_george",  label: "George",  desc: "British male" },
  { id: "af_nova",    label: "Nova",    desc: "Bright American female" },
  { id: "am_liam",    label: "Liam",    desc: "American male" },
  { id: "af_bella",   label: "Bella",   desc: "American female" },
  { id: "bm_lewis",   label: "Lewis",   desc: "British male" },
];

type Props = {
  agent: Agent;
  isActive: boolean;
  onVoiceChange: (agentId: string, voice: string) => void;
};

export default function AgentCard({ agent, isActive, onVoiceChange }: Props) {
  return (
    <div
      className={`flex items-center gap-3 px-4 py-3 rounded-xl border transition-all duration-300 ${
        isActive ? "scale-105" : "border-gray-800 bg-gray-900"
      }`}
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
        <div className="flex items-center gap-2 mb-1">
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

        {/* Model badge */}
        <div className="flex items-center gap-1.5 mb-1.5">
          <span className="text-[10px] px-1.5 py-0.5 rounded bg-gray-800 text-gray-500 font-mono">kokoro-82m</span>
          <span className="text-[10px] px-1.5 py-0.5 rounded bg-gray-800 text-gray-500 font-mono">claude-haiku</span>
        </div>

        {/* Voice dropdown */}
        <select
          value={agent.voice_id}
          onChange={(e) => onVoiceChange(agent.agent_id, e.target.value)}
          className="text-xs bg-gray-800 border border-gray-700 rounded-lg px-2 py-1 text-gray-400 hover:border-gray-500 focus:outline-none focus:border-indigo-500 transition-colors cursor-pointer"
          style={{ color: isActive ? agent.color : undefined }}
          onClick={(e) => e.stopPropagation()}
        >
          {KOKORO_VOICES.map((v) => (
            <option key={v.id} value={v.id}>
              {v.label} — {v.desc}
            </option>
          ))}
        </select>
      </div>
    </div>
  );
}
