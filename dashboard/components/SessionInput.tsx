"use client";

import { useState, useRef } from "react";

export type AgentDef = {
  name: string;
  persona: string;
};

type Props = {
  onSubmit: (sessionName: string, agents: AgentDef[], vocab: string) => void;
  disabled: boolean;
};

const EMPTY_AGENT = (): AgentDef => ({ name: "", persona: "" });

const PRESETS: { label: string; sessionName: string; vocab?: string; agents: AgentDef[] }[] = [
  {
    label: "Glidewell Dental",
    sessionName: "Glidewell Dental",
    vocab: "BruxZir, Vivaneer, zirconia",
    agents: [
      {
        name: "Solutions Support",
        persona: "You are a knowledgeable, friendly support agent for Glidewell Dental's "
          + "product solutions — dental lab work, implants, and restorative and prosthodontic "
          + "products. Help users find the right Glidewell product or service, answer questions "
          + "about pricing, ordering, and specifications, and search the web when you need "
          + "current details.",
      },
      {
        name: "Education Courses",
        persona: "You are a helpful advisor for Glidewell Dental's continuing education "
          + "programs — online CE courses, in-person workshops, and certification tracks for "
          + "dental professionals. Help users find courses that match their interests (implants, "
          + "restorative dentistry, etc.), explain formats and credit hours, and search the web "
          + "for current course listings.",
      },
    ],
  },
];

export default function SessionInput({ onSubmit, disabled }: Props) {
  const [sessionName, setSessionName] = useState("");
  const [vocab, setVocab] = useState("");
  const [agents, setAgents] = useState<AgentDef[]>([EMPTY_AGENT()]);
  // Which agent index (if any) is currently recording via mic
  const [listeningIdx, setListeningIdx] = useState<number | null>(null);
  const recognitionRef = useRef<any>(null);

  const updateAgent = (i: number, field: keyof AgentDef, value: string) =>
    setAgents((prev) => prev.map((a, idx) => idx === i ? { ...a, [field]: value } : a));

  const addAgent = () => {
    if (agents.length < 4) setAgents((prev) => [...prev, EMPTY_AGENT()]);
  };

  const removeAgent = (i: number) => {
    stopMic();
    setAgents((prev) => prev.filter((_, idx) => idx !== i));
  };

  const stopMic = () => {
    recognitionRef.current?.stop();
    recognitionRef.current = null;
    setListeningIdx(null);
  };

  const toggleMic = (i: number) => {
    const SR = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (!SR) { alert("Speech recognition not available. Use Chrome."); return; }

    if (listeningIdx === i) { stopMic(); return; }
    stopMic(); // stop any previously active mic

    const rec = new SR();
    rec.continuous = true;
    rec.interimResults = false;
    rec.lang = "en-US";
    rec.onresult = (e: any) => {
      const transcript = Array.from(e.results as SpeechRecognitionResultList)
        .slice(e.resultIndex)
        .map((r: any) => r[0].transcript)
        .join(" ")
        .trim();
      if (transcript) {
        setAgents((prev) => prev.map((a, idx) =>
          idx === i ? { ...a, persona: (a.persona ? a.persona + " " : "") + transcript } : a
        ));
      }
    };
    rec.onerror = () => stopMic();
    rec.onend = () => {
      // continuous mode fires onend when the browser auto-pauses — restart
      if (recognitionRef.current === rec) {
        try { rec.start(); } catch { stopMic(); }
      }
    };
    recognitionRef.current = rec;
    setListeningIdx(i);
    rec.start();
  };

  const canLaunch =
    !disabled &&
    agents.length > 0 &&
    agents.every((a) => a.name.trim() && a.persona.trim());

  const handleSubmit = () => {
    if (!canLaunch) return;
    stopMic();
    const name = sessionName.trim() || agents[0].name.trim();
    onSubmit(name, agents, vocab.trim());
  };

  const applyPreset = (preset: (typeof PRESETS)[number]) => {
    stopMic();
    setSessionName(preset.sessionName);
    setVocab(preset.vocab ?? "");
    setAgents(preset.agents.map((a) => ({ ...a })));
  };

  return (
    <div className="space-y-5">
      {/* Presets */}
      <div>
        <label className="block text-xs font-medium text-gray-500 uppercase tracking-wider mb-1.5">
          Quick start
        </label>
        <div className="flex flex-wrap gap-2">
          {PRESETS.map((p) => (
            <button
              key={p.label}
              onClick={() => applyPreset(p)}
              disabled={disabled}
              className="px-3 py-1.5 rounded-lg border border-gray-700 bg-gray-900/60 text-xs text-gray-400 hover:border-indigo-500/60 hover:text-indigo-300 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
            >
              {p.label}
            </button>
          ))}
        </div>
      </div>

      {/* Session name */}
      <div>
        <label className="block text-xs font-medium text-gray-500 uppercase tracking-wider mb-1.5">
          Session name <span className="normal-case font-normal">(optional)</span>
        </label>
        <input
          type="text"
          value={sessionName}
          onChange={(e) => setSessionName(e.target.value)}
          placeholder="My session"
          disabled={disabled}
          className="w-full bg-gray-900 border border-gray-700 focus:border-indigo-500/70 rounded-xl px-3 py-2 text-sm text-gray-100 placeholder-gray-600 focus:outline-none transition-colors"
        />
      </div>

      {/* Important words (ASR vocab bias) */}
      <div>
        <label className="block text-xs font-medium text-gray-500 uppercase tracking-wider mb-1.5">
          Important words <span className="normal-case font-normal">(optional)</span>
        </label>
        <input
          type="text"
          value={vocab}
          onChange={(e) => setVocab(e.target.value)}
          placeholder="Names, brands, jargon — comma-separated (e.g. BruxZir, Vivaneer, zirconia)"
          disabled={disabled}
          className="w-full bg-gray-900 border border-gray-700 focus:border-indigo-500/70 rounded-xl px-3 py-2 text-sm text-gray-100 placeholder-gray-600 focus:outline-none transition-colors"
        />
        <p className="text-[11px] text-gray-600 mt-1">
          Biases speech recognition toward these terms. We also search the web to
          auto-discover related product names and jargon.
        </p>
      </div>

      {/* Agent rows */}
      <div className="space-y-3">
        <label className="block text-xs font-medium text-gray-500 uppercase tracking-wider">
          Agents
        </label>

        {agents.map((agent, i) => {
          const isListening = listeningIdx === i;
          return (
            <div
              key={i}
              className={`rounded-xl border bg-gray-900/60 p-4 space-y-3 transition-colors ${
                isListening ? "border-red-500/60" : "border-gray-700"
              }`}
            >
              {/* Name row */}
              <div className="flex items-center gap-3">
                <span className="text-xs font-semibold text-gray-500 w-16 shrink-0">
                  Agent {i + 1}
                </span>
                <input
                  type="text"
                  value={agent.name}
                  onChange={(e) => updateAgent(i, "name", e.target.value)}
                  placeholder="Name (e.g. Sage, Critic, Coach…)"
                  disabled={disabled}
                  className="flex-1 bg-gray-800 border border-gray-700 focus:border-indigo-500/60 rounded-lg px-3 py-1.5 text-sm text-gray-100 placeholder-gray-600 focus:outline-none transition-colors"
                />
                {agents.length > 1 && (
                  <button
                    onClick={() => removeAgent(i)}
                    disabled={disabled}
                    title="Remove agent"
                    className="text-gray-600 hover:text-red-400 transition-colors disabled:opacity-40"
                  >
                    <XIcon />
                  </button>
                )}
              </div>

              {/* Persona row */}
              <div className="relative">
                <textarea
                  value={agent.persona}
                  onChange={(e) => updateAgent(i, "persona", e.target.value)}
                  placeholder={`System prompt — describe this agent's personality, expertise, and speaking style.\nE.g. "You are a sharp, witty science communicator. You love thought experiments and always ground ideas in evidence. Speak in crisp, punchy sentences."`}
                  disabled={disabled}
                  rows={4}
                  className={`w-full bg-gray-800 border rounded-lg px-3 py-2 pr-10 text-sm text-gray-100 placeholder-gray-600 focus:outline-none transition-colors resize-none leading-relaxed ${
                    isListening
                      ? "border-red-500/60 focus:border-red-500/60"
                      : "border-gray-700 focus:border-indigo-500/60"
                  }`}
                />
                {/* Mic button — top-right corner of textarea */}
                <button
                  onClick={() => toggleMic(i)}
                  disabled={disabled}
                  title={isListening ? "Stop dictating" : "Dictate persona"}
                  className={`absolute top-2 right-2 p-1.5 rounded-lg transition-all ${
                    isListening
                      ? "bg-red-600/20 text-red-400 animate-pulse"
                      : "text-gray-600 hover:text-gray-400 hover:bg-gray-700/50"
                  } disabled:opacity-40 disabled:cursor-not-allowed`}
                >
                  <MicIcon active={isListening} />
                </button>
              </div>

              {isListening && (
                <p className="text-xs text-red-400/80 flex items-center gap-1.5">
                  <span className="inline-block w-1.5 h-1.5 rounded-full bg-red-500 animate-pulse" />
                  Listening… speak the persona and click the mic to stop.
                </p>
              )}
            </div>
          );
        })}

        {agents.length < 4 && (
          <button
            onClick={addAgent}
            disabled={disabled}
            className="w-full py-2 rounded-xl border border-dashed border-gray-700 text-xs text-gray-500 hover:border-gray-500 hover:text-gray-400 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
          >
            + Add agent
          </button>
        )}
      </div>

      {/* Launch */}
      <div className="flex items-center justify-between pt-1">
        <span className="text-xs text-gray-600">
          {agents.length} agent{agents.length !== 1 ? "s" : ""} · max 4
        </span>
        <button
          onClick={handleSubmit}
          disabled={!canLaunch}
          className="px-5 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed text-xs font-semibold transition-colors"
        >
          {disabled ? "Starting…" : "Launch session"}
        </button>
      </div>
    </div>
  );
}

function MicIcon({ active }: { active: boolean }) {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none"
      stroke={active ? "#f87171" : "currentColor"} strokeWidth="2"
      strokeLinecap="round" strokeLinejoin="round">
      <rect x="9" y="2" width="6" height="11" rx="3"/>
      <path d="M5 10a7 7 0 0 0 14 0"/>
      <line x1="12" y1="19" x2="12" y2="22"/>
      <line x1="8" y1="22" x2="16" y2="22"/>
    </svg>
  );
}

function XIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none"
      stroke="currentColor" strokeWidth="2" strokeLinecap="round">
      <line x1="18" y1="6" x2="6" y2="18"/>
      <line x1="6" y1="6" x2="18" y2="18"/>
    </svg>
  );
}
