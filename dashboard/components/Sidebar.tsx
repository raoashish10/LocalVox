"use client";

import type { SessionEntry } from "@/app/page";

type Props = {
  sessions: SessionEntry[];
  activeId: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
};

export default function Sidebar({ sessions, activeId, onSelect, onNew }: Props) {
  return (
    <aside className="w-64 shrink-0 border-r border-gray-800 bg-gray-950 flex flex-col h-screen">
      {/* Header */}
      <div className="px-4 py-4 border-b border-gray-800">
        <p className="text-xs font-semibold text-gray-400 uppercase tracking-widest">Voice Agent Platform</p>
      </div>

      {/* New session button */}
      <div className="px-3 pt-3 pb-2">
        <button
          onClick={onNew}
          className="w-full flex items-center gap-2 px-3 py-2 rounded-lg border border-dashed border-gray-700 text-gray-500 hover:border-indigo-500/60 hover:text-indigo-400 text-xs font-medium transition-all"
        >
          <PlusIcon />
          New session
        </button>
      </div>

      {/* Session list */}
      <div className="flex-1 overflow-y-auto px-3 pb-4 space-y-1">
        {sessions.length === 0 && (
          <p className="text-xs text-gray-600 px-2 pt-4 text-center leading-relaxed">
            No sessions yet.<br />Create one to get started.
          </p>
        )}
        {sessions.map((s) => (
          <button
            key={s.id}
            onClick={() => onSelect(s.id)}
            className={`w-full text-left rounded-lg px-3 py-2.5 transition-all group ${
              activeId === s.id
                ? "bg-indigo-600/20 border border-indigo-500/40"
                : "border border-transparent hover:bg-gray-800/60"
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className={`text-sm font-medium truncate ${activeId === s.id ? "text-indigo-300" : "text-gray-300"}`}>
                {s.name}
              </span>
              <StatusDot state={s.state} />
            </div>
            {s.agents.length > 0 && (
              <div className="flex gap-1 mt-1.5 flex-wrap">
                {s.agents.map((a) => (
                  <span
                    key={a.agent_id}
                    className="text-[10px] px-1.5 py-0.5 rounded-full font-medium"
                    style={{ backgroundColor: a.color + "22", color: a.color }}
                  >
                    {a.name}
                  </span>
                ))}
              </div>
            )}
            {s.agents.length === 0 && (
              <p className="text-[10px] text-gray-600 mt-1">Defining agents…</p>
            )}
          </button>
        ))}
      </div>
    </aside>
  );
}

function StatusDot({ state }: { state: string }) {
  if (state === "speaking" || state === "thinking")
    return <span className="w-1.5 h-1.5 rounded-full bg-indigo-400 animate-pulse shrink-0" />;
  if (state === "ready")
    return <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 shrink-0" />;
  if (state === "error")
    return <span className="w-1.5 h-1.5 rounded-full bg-red-500 shrink-0" />;
  return null;
}

function PlusIcon() {
  return (
    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
      <line x1="12" y1="5" x2="12" y2="19" />
      <line x1="5" y1="12" x2="19" y2="12" />
    </svg>
  );
}
