"use client";

export type ToolInfo = { name: string; description: string };

export const TOOL_ICONS: Record<string, string> = {
  web_search: "🔍",
  get_current_datetime: "🕐",
  calculator: "🧮",
};

type Props = {
  tools: ToolInfo[];
};

export default function ToolsBar({ tools }: Props) {
  if (tools.length === 0) return null;

  return (
    <div className="flex items-center gap-1.5 flex-wrap">
      <span className="text-[10px] uppercase tracking-wider text-gray-600 mr-0.5">Tools</span>
      {tools.map((t) => (
        <span
          key={t.name}
          title={t.description}
          className="flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded bg-gray-800 border border-gray-700 text-gray-400 font-mono cursor-default hover:border-gray-500 hover:text-gray-300 transition-colors"
        >
          <span>{TOOL_ICONS[t.name] ?? "🛠️"}</span>
          {t.name}
        </span>
      ))}
    </div>
  );
}
