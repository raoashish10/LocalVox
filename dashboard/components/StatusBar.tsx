"use client";

type State = "defining" | "idle" | "starting" | "ready" | "thinking" | "speaking" | "error";

type Props = {
  state: State;
};

const STATE_LABELS: Record<State, string> = {
  defining: "Defining",
  idle: "Ready",
  starting: "Spinning up…",
  ready: "Listening",
  thinking: "Routing…",
  speaking: "Speaking",
  error: "Error",
};

const STATE_COLORS: Record<State, string> = {
  defining: "bg-gray-600",
  idle: "bg-gray-600",
  starting: "bg-yellow-500 animate-pulse",
  ready: "bg-green-500",
  thinking: "bg-yellow-500 animate-pulse",
  speaking: "bg-indigo-500 animate-pulse",
  error: "bg-red-500",
};

export default function StatusBar({ state }: Props) {
  return (
    <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-gray-900 border border-gray-800">
      <span className={`w-2 h-2 rounded-full ${STATE_COLORS[state]}`} />
      <span className="text-gray-300 text-xs font-medium">{STATE_LABELS[state]}</span>
    </div>
  );
}
