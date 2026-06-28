"use client";

type State = "idle" | "starting" | "running" | "done" | "error";

type Props = {
  state: State;
  topic: string;
  activeTurn: number;
};

const STATE_LABELS: Record<State, string> = {
  idle: "Ready",
  starting: "Parsing…",
  running: "Live",
  done: "Complete",
  error: "Error",
};

const STATE_COLORS: Record<State, string> = {
  idle: "bg-gray-600",
  starting: "bg-yellow-500 animate-pulse",
  running: "bg-green-500 animate-pulse",
  done: "bg-indigo-500",
  error: "bg-red-500",
};

export default function StatusBar({ state, topic, activeTurn }: Props) {
  return (
    <div className="flex items-center gap-3 text-sm">
      {topic && (
        <span className="text-gray-400 max-w-xs truncate hidden sm:block">
          &ldquo;{topic}&rdquo;
        </span>
      )}
      {state === "running" && activeTurn > 0 && (
        <span className="text-gray-500 text-xs">Turn {activeTurn} / 6</span>
      )}
      <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-gray-900 border border-gray-800">
        <span className={`w-2 h-2 rounded-full ${STATE_COLORS[state]}`} />
        <span className="text-gray-300 text-xs font-medium">{STATE_LABELS[state]}</span>
      </div>
    </div>
  );
}
