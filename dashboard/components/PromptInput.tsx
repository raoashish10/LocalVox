"use client";

import { useState, useRef, KeyboardEvent } from "react";

const API = "http://localhost:8000";

type Props = {
  onSubmit: (text: string) => void;
  disabled: boolean;
  onInterrupt: () => void;
  onRecordingChange?: (active: boolean) => void;
};

export default function PromptInput({ onSubmit, disabled, onInterrupt, onRecordingChange }: Props) {
  const [value, setValue] = useState("");
  const [listening, setListening] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const submittingRef = useRef(false);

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

  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      chunksRef.current = [];

      const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? "audio/webm;codecs=opus"
        : "audio/webm";

      const recorder = new MediaRecorder(stream, { mimeType });
      recorder.ondataavailable = (e) => { if (e.data.size > 0) chunksRef.current.push(e.data); };
      recorder.onstop = async () => {
        // Stop all tracks to release mic
        stream.getTracks().forEach((t) => t.stop());
        setListening(false);
        onRecordingChange?.(false);
        setTranscribing(true);
        try {
          const blob = new Blob(chunksRef.current, { type: mimeType });
          const form = new FormData();
          form.append("audio", blob, "recording.webm");
          const res = await fetch(`${API}/transcribe`, { method: "POST", body: form });
          if (res.ok) {
            const { text } = await res.json();
            if (text) {
              setValue(text);
              // small delay so user sees the transcript before auto-submit
              setTimeout(() => submit(text), 150);
            }
          }
        } catch (e) {
          console.error("Transcription failed", e);
        } finally {
          setTranscribing(false);
        }
      };

      mediaRecorderRef.current = recorder;
      recorder.start();
      setListening(true);
      onRecordingChange?.(true);   // pause the barge-in mic monitor so it doesn't double-submit this utterance
      onInterrupt(); // interrupt any playing audio when mic starts
    } catch {
      alert("Microphone access denied.");
    }
  };

  const stopRecording = () => {
    mediaRecorderRef.current?.stop();
    mediaRecorderRef.current = null;
  };

  const toggleMic = () => {
    if (listening) {
      stopRecording();
    } else {
      startRecording();
    }
  };

  const micLabel = transcribing ? "…" : listening ? "Stop" : disabled ? "Interrupt" : "Mic";

  return (
    <div className={`flex gap-2 rounded-2xl border transition-colors p-2 ${
      listening ? "border-red-500/60 bg-red-950/10"
      : transcribing ? "border-yellow-500/40 bg-yellow-950/10"
      : "border-gray-700 focus-within:border-indigo-500/70 bg-gray-900/60"
    }`}>
      <input
        type="text"
        className="flex-1 bg-transparent px-3 py-2 text-sm text-gray-100 placeholder-gray-600 focus:outline-none"
        placeholder={
          transcribing ? "Transcribing…"
          : listening ? "Recording…"
          : disabled ? "Agent is responding…"
          : "Ask something, or click the mic…"
        }
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={onKey}
        disabled={disabled || transcribing}
        autoFocus
      />

      {/* Mic — always enabled so user can interrupt mid-playback */}
      <button
        onClick={toggleMic}
        disabled={transcribing}
        title={listening ? "Stop recording" : disabled ? "Speak to interrupt" : "Speak prompt"}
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
