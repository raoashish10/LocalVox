"use client";

import { useState, useRef, useEffect, KeyboardEvent } from "react";

type Props = {
  onSubmit: (text: string) => void;
  disabled: boolean;
};


export default function SessionInput({ onSubmit, disabled }: Props) {
  const [value, setValue] = useState("");
  const [listening, setListening] = useState(false);
  const recognitionRef = useRef<any>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Auto-resize textarea
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  }, [value]);

  const submit = () => {
    const trimmed = value.trim();
    if (!trimmed || disabled) return;
    onSubmit(trimmed);
    setValue("");
  };

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); }
  };

  const toggleMic = () => {
    const SR = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (!SR) { alert("Speech recognition not supported. Use Chrome."); return; }
    if (listening) { recognitionRef.current?.stop(); setListening(false); return; }

    const rec = new SR();
    rec.continuous = false;
    rec.interimResults = false;
    rec.lang = "en-US";
    rec.onresult = (e: any) => {
      const t = e.results[0][0].transcript;
      setValue((prev) => prev ? `${prev} ${t}` : t);
    };
    rec.onend = () => setListening(false);
    rec.onerror = () => setListening(false);
    recognitionRef.current = rec;
    rec.start();
    setListening(true);
  };

  return (
    <div className="space-y-4">
      {/* Input card */}
      <div className={`rounded-2xl border transition-colors ${listening ? "border-red-500/60" : "border-gray-700 focus-within:border-indigo-500/70"} bg-gray-900/60 backdrop-blur-sm`}>
        <textarea
          ref={textareaRef}
          className="w-full bg-transparent px-4 pt-4 pb-2 text-sm text-gray-100 placeholder-gray-600 resize-none focus:outline-none min-h-[56px] max-h-64 overflow-y-auto leading-relaxed"
          placeholder={listening ? "Listening…" : "Describe your agents and what they should discuss…"}
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={onKey}
          disabled={disabled}
          rows={1}
        />

        {/* Toolbar */}
        <div className="flex items-center justify-between px-3 pb-3 pt-1">
          <div className="flex items-center gap-2">
            {/* Mic */}
            <button
              onClick={toggleMic}
              disabled={disabled}
              title={listening ? "Stop recording" : "Speak agent definition"}
              className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium transition-all border ${
                listening
                  ? "bg-red-600/20 border-red-500/60 text-red-400 animate-pulse"
                  : "bg-transparent border-gray-700 text-gray-500 hover:border-gray-500 hover:text-gray-300"
              } disabled:opacity-40 disabled:cursor-not-allowed`}
            >
              <MicIcon active={listening} size={13} />
              {listening ? "Stop" : "Voice"}
            </button>

          </div>

          <div className="flex items-center gap-2">
            <span className="text-xs text-gray-600">↵ to launch</span>
            <button
              onClick={submit}
              disabled={disabled || !value.trim()}
              className="px-4 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed text-xs font-semibold transition-colors"
            >
              {disabled ? "Starting…" : "Launch"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

function MicIcon({ active, size = 16 }: { active: boolean; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke={active ? "#f87171" : "currentColor"} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <rect x="9" y="2" width="6" height="11" rx="3"/>
      <path d="M5 10a7 7 0 0 0 14 0"/>
      <line x1="12" y1="19" x2="12" y2="22"/>
      <line x1="8" y1="22" x2="16" y2="22"/>
    </svg>
  );
}
