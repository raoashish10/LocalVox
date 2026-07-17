"use client";

import { useState, useEffect, useRef, KeyboardEvent } from "react";
import type { MicState } from "@/app/page";

type Props = {
  onSubmit: (text: string) => void;
  disabled: boolean;
  micState: MicState;
  liveTranscript: string;
  onStartDictation: () => void;
  onStopDictation: () => void;
  listeningEnabled: boolean;
  onToggleListening: () => void;
};

export default function PromptInput({
  onSubmit, disabled, micState, liveTranscript, onStartDictation, onStopDictation,
  listeningEnabled, onToggleListening,
}: Props) {
  const [value, setValue] = useState("");
  const submittingRef = useRef(false);

  const listening = micState === "listening";
  const transcribing = micState === "transcribing";
  // Hands-free VAD listening is always on while idle — not the same as the
  // manual dictation `listening` state above, but deserves its own visible cue
  // instead of leaving the user to notice only a small badge in the header.
  const handsFreeListening = listeningEnabled && !disabled && !listening && !transcribing;

  // Mirror the live rolling-buffer transcript into the input — while manually
  // dictating, or while hands-free listening picks up (confirmed) speech.
  // Both ASR paths re-transcribe their growing buffer and stream partials
  // back the same way; this just reflects whichever one is currently live.
  useEffect(() => {
    if (listening || handsFreeListening) setValue(liveTranscript);
  }, [liveTranscript, listening, handsFreeListening]);

  // The dictation auto-submit path (page.tsx sends the transcript straight to
  // sendPrompt on "dictation_result") bypasses submit() below, so it never
  // clears the box on its own — clear whenever the agent starts working on
  // what was just sent, regardless of which path triggered it.
  useEffect(() => {
    if (disabled) setValue("");
  }, [disabled]);

  const submit = (text?: string) => {
    const trimmed = (text ?? value).trim();
    if (!trimmed || disabled || submittingRef.current) return;
    submittingRef.current = true;
    onSubmit(trimmed);
    setValue("");
    setTimeout(() => { submittingRef.current = false; }, 500);
  };

  const onKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") { e.preventDefault(); submit(); }
  };

  const toggleMic = () => {
    if (listening) {
      onStopDictation();
    } else {
      setValue("");
      onStartDictation();
    }
  };

  const micLabel = transcribing ? "…" : listening ? "Stop" : disabled ? "Interrupt" : "Mic";

  return (
    <div className={`flex gap-2 rounded-2xl border transition-colors p-2 ${
      listening ? "border-red-500/60 bg-red-950/10"
      : transcribing ? "border-yellow-500/40 bg-yellow-950/10"
      : handsFreeListening ? "border-emerald-500/30 bg-emerald-950/5"
      : "border-gray-700 focus-within:border-indigo-500/70 bg-gray-900/60"
    }`}>
      {/* Voice mode toggle — starts OFF; stays exactly as the user left it until
          they click it again (nothing else flips this automatically). */}
      <button
        onClick={onToggleListening}
        title={listeningEnabled ? "Stop voice mode (pauses hands-free voice input and barge-in)" : "Start voice mode"}
        className={`flex items-center gap-1.5 pl-2 pr-2.5 shrink-0 rounded-xl text-xs font-medium transition-colors ${
          listeningEnabled ? "text-emerald-400" : "text-gray-500 hover:text-gray-300"
        }`}
      >
        {listeningEnabled ? <ListeningWave active={handsFreeListening} /> : <MutedIcon />}
        {listeningEnabled ? "Stop" : "Start"}
      </button>
      <input
        type="text"
        className="flex-1 bg-transparent px-3 py-2 text-sm text-gray-100 placeholder-gray-600 focus:outline-none"
        placeholder={
          !listeningEnabled ? "Click Start for voice mode, or type…"
          : transcribing ? "Transcribing…"
          : listening ? "Listening…"
          : disabled ? "Agent is responding…"
          : "Listening — just start talking, or type…"
        }
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={onKey}
        disabled={disabled || transcribing || listening}
        autoFocus
      />

      {/* Mic — always enabled so user can interrupt mid-playback */}
      <button
        onClick={toggleMic}
        disabled={transcribing}
        title={listening ? "Stop dictating" : disabled ? "Speak to interrupt" : "Speak prompt"}
        className={`flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium transition-all border ${
          listening
            ? "bg-red-600/20 border-red-500/60 text-red-400 animate-pulse"
            : transcribing
            ? "border-yellow-500/40 text-yellow-400"
            : disabled
            ? "border-indigo-500/40 text-indigo-400 hover:border-indigo-400"
            : "border-gray-700 text-gray-500 hover:border-gray-500 hover:text-gray-300"
        } disabled:opacity-40 disabled:cursor-not-allowed`}
      >
        <MicIcon active={listening} transcribing={transcribing} />
        {micLabel}
      </button>

      <button
        onClick={() => submit()}
        disabled={disabled || !value.trim() || transcribing}
        className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed text-xs font-semibold transition-colors"
      >
        Send
      </button>
    </div>
  );
}

function ListeningWave({ active }: { active: boolean }) {
  return (
    <span className="flex items-end gap-0.5 h-3.5">
      {[0, 1, 2].map((i) => (
        <span
          key={i}
          className={`w-0.5 rounded-full ${active ? "bg-emerald-500 animate-pulse" : "bg-gray-600"}`}
          style={{ height: `${6 + i * 3}px`, animationDelay: active ? `${i * 0.2}s` : undefined }}
        />
      ))}
    </span>
  );
}

function MutedIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#6b7280" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <rect x="9" y="2" width="6" height="11" rx="3"/>
      <path d="M5 10a7 7 0 0 0 11.5 5.3M19 10a7 7 0 0 1-1.02 3.65"/>
      <line x1="12" y1="19" x2="12" y2="22"/>
      <line x1="8" y1="22" x2="16" y2="22"/>
      <line x1="3" y1="3" x2="21" y2="21" stroke="#f87171"/>
    </svg>
  );
}

function MicIcon({ active, transcribing }: { active: boolean; transcribing: boolean }) {
  if (transcribing) {
    return (
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#facc15" strokeWidth="2" strokeLinecap="round">
        <circle cx="12" cy="12" r="3" /><circle cx="12" cy="12" r="8" strokeOpacity="0.3" />
      </svg>
    );
  }
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke={active ? "#f87171" : "currentColor"} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <rect x="9" y="2" width="6" height="11" rx="3"/>
      <path d="M5 10a7 7 0 0 0 14 0"/>
      <line x1="12" y1="19" x2="12" y2="22"/>
      <line x1="8" y1="22" x2="16" y2="22"/>
    </svg>
  );
}
