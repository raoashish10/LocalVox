"use client";

import { useState } from "react";
import { Trace, TraceSpan } from "@/app/page";

// Same color language as ARCHITECTURE.md's mermaid pipeline diagram: teal for
// a pluggable local/cloud backend (STT, TTS), purple for the LLM reasoning
// core, gray for the (non-pluggable) mic/VAD capture stage.
const STAGE_COLOR: Record<string, { bg: string; border: string; text: string }> = {
  "mic+vad": { bg: "#6b728015", border: "#6b7280", text: "#9ca3af" },
  stt:       { bg: "#14b8a615", border: "#14b8a6", text: "#5eead4" },
  llm:       { bg: "#8b5cf615", border: "#8b5cf6", text: "#c4b5fd" },
  tts:       { bg: "#14b8a615", border: "#14b8a6", text: "#5eead4" },
};

const STAGE_LABEL: Record<string, string> = {
  "mic+vad": "Mic + VAD",
  stt: "STT",
  llm: "LLM agent",
  tts: "TTS",
};

function stageDetail(s: TraceSpan): string {
  if (s.name === "stt" && s.backend) return String(s.backend);
  if (s.name === "llm" && s.agent) return String(s.agent);
  if (s.name === "tts" && s.model) return String(s.model);
  return "";
}

export default function TraceWaterfall({ trace }: { trace: Trace }) {
  const [open, setOpen] = useState(false);
  const { spans, total_ms } = trace;
  if (spans.length === 0 || total_ms <= 0) return null;

  if (!open) {
    return (
      <button
        onClick={() => setOpen(true)}
        className="mt-2 inline-flex items-center gap-1.5 text-[10px] font-mono text-gray-600 hover:text-gray-400 transition-colors"
      >
        <span className="w-1.5 h-1.5 rounded-full bg-gray-600" />
        {spans.length} steps · {total_ms.toFixed(0)}ms · view trace
      </button>
    );
  }

  return (
    <div className="mt-2 w-[200px]">
      <button
        onClick={() => setOpen(false)}
        className="mb-2 text-[10px] font-mono text-gray-600 hover:text-gray-400 transition-colors"
      >
        {total_ms.toFixed(0)}ms total · hide
      </button>
      <div className="flex flex-col items-center">
        <Endpoint label="Start" />
        <Arrow />
        {spans.map((s, i) => (
          <div key={`${s.name}-${i}`} className="flex flex-col items-center w-full">
            <Step span={s} />
            <Arrow />
          </div>
        ))}
        <Endpoint label="End" />
      </div>
    </div>
  );
}

function Endpoint({ label }: { label: string }) {
  return (
    <div className="w-14 h-14 rounded-full flex items-center justify-center text-[11px] font-medium text-amber-200 bg-amber-500/15 border border-amber-500/50 shrink-0">
      {label}
    </div>
  );
}

function Arrow() {
  return (
    <svg width="16" height="20" viewBox="0 0 16 20" className="shrink-0">
      <line x1="8" y1="0" x2="8" y2="13" stroke="#4b5563" strokeWidth="1.5" />
      <path d="M4 11 L8 17 L12 11" fill="none" stroke="#4b5563" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function Step({ span }: { span: TraceSpan }) {
  const c = STAGE_COLOR[span.name] ?? { bg: "#6b728015", border: "#6b7280", text: "#9ca3af" };
  const detail = stageDetail(span);
  return (
    <div
      className="w-full rounded-lg px-3 py-2 text-center border"
      style={{ backgroundColor: c.bg, borderColor: c.border }}
    >
      <div className="text-xs font-medium" style={{ color: c.text }}>
        {STAGE_LABEL[span.name] ?? span.name}
      </div>
      <div className="text-[10px] font-mono text-gray-500 mt-0.5">
        {detail && <span className="mr-1">{detail} ·</span>}
        {span.duration_ms.toFixed(0)}ms
      </div>
    </div>
  );
}
