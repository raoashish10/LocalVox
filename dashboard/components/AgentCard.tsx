"use client";

import { Agent } from "@/app/page";

// Shape returned by GET /models — the source of truth for which TTS backends
// are actually available (local models AND any cloud backend, e.g. Cartesia,
// that's registered server-side). Fetched once in page.tsx and passed down.
export type ModelInfo = {
  model_id: string;
  label: string;
  size_mb: number;
  description: string;
  voices: { id: string; label: string }[];
};

// Hardcoded fallback — used only until the /models fetch resolves (or if it
// fails), so the dropdown isn't empty on first paint. This previously silently
// went stale (missing a cloud backend added only server-side) because nothing
// actually fetched /models; `models` prop below is now the real source.
const FALLBACK_MODELS: ModelInfo[] = [
  {
    model_id: "kokoro", label: "Kokoro 82M", size_mb: 82, description: "",
    voices: [
      { id: "af_heart",   label: "Heart" },
      { id: "am_michael", label: "Michael" },
      { id: "bf_emma",    label: "Emma" },
      { id: "bm_george",  label: "George" },
      { id: "af_nova",    label: "Nova" },
      { id: "am_liam",    label: "Liam" },
    ],
  },
  {
    model_id: "piper", label: "Piper ONNX", size_mb: 55, description: "",
    voices: [
      { id: "en_US-ryan-high",     label: "Ryan (US)" },
      { id: "en_US-lessac-medium", label: "Lessac (US)" },
      { id: "en_GB-alan-medium",   label: "Alan (GB)" },
    ],
  },
];

type Props = {
  agent: Agent;
  isActive: boolean;
  models?: ModelInfo[];   // from GET /models; falls back to FALLBACK_MODELS if empty/unset
  onVoiceChange: (agentId: string, voice: string) => void;
  onModelChange: (agentId: string, modelId: string) => void;
};

export default function AgentCard({ agent, isActive, models, onVoiceChange, onModelChange }: Props) {
  const allModels = models && models.length > 0 ? models : FALLBACK_MODELS;
  const modelMeta = allModels.find((m) => m.model_id === agent.model_id);
  const voices = modelMeta?.voices ?? [];

  return (
    <div
      className={`flex items-start gap-3 px-4 py-3 rounded-xl border transition-all duration-300 ${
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
        className="w-9 h-9 rounded-full flex items-center justify-center text-sm font-bold text-white shrink-0 mt-0.5"
        style={{ backgroundColor: agent.color }}
      >
        {agent.name[0].toUpperCase()}
      </div>

      <div className="min-w-0 flex-1">
        {/* Name + speaking dots */}
        <div className="flex items-center gap-2 mb-1.5">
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

        {/* Model selector */}
        <div className="flex items-center gap-1.5 mb-1.5">
          <select
            value={agent.model_id}
            onChange={(e) => onModelChange(agent.agent_id, e.target.value)}
            onClick={(e) => e.stopPropagation()}
            className="text-[10px] bg-gray-800 border border-gray-700 rounded px-1.5 py-0.5 text-indigo-400 font-mono hover:border-indigo-500/60 focus:outline-none transition-colors cursor-pointer"
          >
            {allModels.map((m) => (
              <option key={m.model_id} value={m.model_id}>
                {m.label} {m.size_mb > 0 ? `(${m.size_mb}MB)` : ""}
              </option>
            ))}
          </select>
          <span className="text-[10px] px-1.5 py-0.5 rounded bg-gray-800 text-gray-500 font-mono">
            claude-haiku
          </span>
        </div>

        {/* Voice selector */}
        <select
          value={agent.voice_id}
          onChange={(e) => onVoiceChange(agent.agent_id, e.target.value)}
          onClick={(e) => e.stopPropagation()}
          className="text-xs bg-gray-800 border border-gray-700 rounded-lg px-2 py-1 text-gray-400 hover:border-gray-500 focus:outline-none focus:border-indigo-500 transition-colors cursor-pointer w-full"
          style={{ color: isActive ? agent.color : undefined }}
        >
          {voices.map((v) => (
            <option key={v.id} value={v.id}>{v.label}</option>
          ))}
        </select>

        {/* Inference metrics */}
        {(agent.ttfa_ms > 0 || agent.model_load_ms > 0) && (
          <div className="flex gap-2 mt-1.5 flex-wrap">
            {agent.ttfa_ms > 0 && (
              <MetricChip label="TTFA" value={`${agent.ttfa_ms.toFixed(0)}ms`} color={agent.color} />
            )}
            {agent.model_load_ms > 0 && (
              <MetricChip label="cold load" value={`${(agent.model_load_ms / 1000).toFixed(1)}s`} color="#f59e0b" />
            )}
          </div>
        )}
      </div>
    </div>
  );
}

function MetricChip({ label, value, color }: { label: string; value: string; color: string }) {
  return (
    <span className="text-[10px] px-1.5 py-0.5 rounded font-mono flex items-center gap-1"
      style={{ backgroundColor: color + "18", color }}>
      <span className="opacity-60">{label}</span>
      <span className="font-semibold">{value}</span>
    </span>
  );
}
