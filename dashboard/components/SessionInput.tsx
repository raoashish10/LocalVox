"use client";

import { useState, KeyboardEvent } from "react";

type Props = {
  onSubmit: (text: string) => void;
  disabled: boolean;
};

const EXAMPLES = [
  "A skeptic and an optimist debate whether AI will replace developers",
  "Three philosophers argue about the meaning of consciousness",
  "A scientist and a poet discuss the nature of time",
];

export default function SessionInput({ onSubmit, disabled }: Props) {
  const [value, setValue] = useState("");

  const submit = () => {
    const trimmed = value.trim();
    if (!trimmed || disabled) return;
    onSubmit(trimmed);
    setValue("");
  };

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  };

  return (
    <div className="space-y-3">
      <div className="flex gap-3">
        <textarea
          className="flex-1 bg-gray-900 border border-gray-700 rounded-xl px-4 py-3 text-sm text-gray-100 placeholder-gray-600 resize-none focus:outline-none focus:border-indigo-500 transition-colors"
          rows={2}
          placeholder="Describe the agents and topic… (e.g. 'A skeptic and an optimist debate AI safety')"
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={onKey}
          disabled={disabled}
        />
        <button
          onClick={submit}
          disabled={disabled || !value.trim()}
          className="px-5 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed text-sm font-medium transition-colors whitespace-nowrap"
        >
          {disabled ? "Running…" : "Launch"}
        </button>
      </div>

      <div className="flex gap-2 flex-wrap">
        {EXAMPLES.map((ex) => (
          <button
            key={ex}
            onClick={() => setValue(ex)}
            disabled={disabled}
            className="text-xs text-gray-500 hover:text-gray-300 border border-gray-800 hover:border-gray-600 rounded-lg px-3 py-1.5 transition-colors disabled:opacity-40"
          >
            {ex.length > 50 ? ex.slice(0, 50) + "…" : ex}
          </button>
        ))}
      </div>
    </div>
  );
}
