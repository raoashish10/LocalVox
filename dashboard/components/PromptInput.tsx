"use client";

import { useState, useRef, KeyboardEvent } from "react";

type Props = {
  onSubmit: (text: string) => void;
  disabled: boolean;
  onInterrupt: () => void;
};

export default function PromptInput({ onSubmit, disabled, onInterrupt }: Props) {
  const [value, setValue] = useState("");
  const [listening, setListening] = useState(false);
  const recognitionRef = useRef<any>(null);

  const submit = (text?: string) => {
    const trimmed = (text ?? value).trim();
    if (!trimmed || disabled) return;
    onSubmit(trimmed);
    setValue("");
  };

  const onKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") { e.preventDefault(); submit(); }
  };

  const toggleMic = () => {
    const SR = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (!SR) { alert("Speech recognition not supported. Use Chrome."); return; }
    if (listening) { recognitionRef.current?.stop(); setListening(false); return; }

    const rec = new SR();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = "en-US";

    let finalTranscript = "";
    rec.onresult = (e: any) => {
      let interim = "";
      for (let i = e.resultIndex; i < e.results.length; i++) {
        if (e.results[i].isFinal) {
          finalTranscript += e.results[i][0].transcript + " ";
        } else {
          interim += e.results[i][0].transcript;
        }
      }
      setValue((finalTranscript + interim).trim());
    };
    // Auto-submit when user clicks Stop
    rec.onend = () => {
      setListening(false);
      if (finalTranscript.trim()) submit(finalTranscript.trim());
    };
    rec.onstart = () => onInterrupt();
    rec.onerror = () => setListening(false);
    recognitionRef.current = rec;
    rec.start();
    setListening(true);
  };

  return (
    <div className={`flex gap-2 rounded-2xl border transition-colors p-2 ${listening ? "border-red-500/60 bg-red-950/10" : "border-gray-700 focus-within:border-indigo-500/70 bg-gray-900/60"}`}>
      <input
        type="text"
        className="flex-1 bg-transparent px-3 py-2 text-sm text-gray-100 placeholder-gray-600 focus:outline-none"
        placeholder={listening ? "Listening…" : disabled ? "Agent is responding…" : "Ask something, or click the mic…"}
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={onKey}
        disabled={disabled}
        autoFocus
      />

      {/* Mic */}
      <button
        onClick={toggleMic}
        disabled={disabled}
        title={listening ? "Stop" : "Speak prompt"}
        className={`flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium transition-all border ${
          listening
            ? "bg-red-600/20 border-red-500/60 text-red-400 animate-pulse"
            : "border-gray-700 text-gray-500 hover:border-gray-500 hover:text-gray-300"
        } disabled:opacity-40 disabled:cursor-not-allowed`}
      >
        <MicIcon active={listening} />
        {listening ? "Stop" : "Mic"}
      </button>

      <button
        onClick={() => submit()}
        disabled={disabled || !value.trim()}
        className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed text-xs font-semibold transition-colors"
      >
        Send
      </button>
    </div>
  );
}

function MicIcon({ active }: { active: boolean }) {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke={active ? "#f87171" : "currentColor"} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <rect x="9" y="2" width="6" height="11" rx="3"/>
      <path d="M5 10a7 7 0 0 0 14 0"/>
      <line x1="12" y1="19" x2="12" y2="22"/>
      <line x1="8" y1="22" x2="16" y2="22"/>
    </svg>
  );
}
