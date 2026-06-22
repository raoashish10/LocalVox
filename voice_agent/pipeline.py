#!/usr/bin/env python3
"""
End-to-end voice agent pipeline with per-hop latency instrumentation.

Pipeline:
  Audio input → STT (Whisper) → LangGraph (Claude Haiku) → TTS (Cartesia) → Audio output

Latency budget targets for a "real-time" feel:
  STT:   ≤ 300 ms  (whisper-base on CPU, or ~100 ms with Cartesia STT)
  LLM:   ≤ 400 ms  (Haiku p50 TTFT is ~100-200 ms)
  TTS:   ≤ 200 ms  (Cartesia sonic-2 TTFA is typically 80-150 ms)
  ─────────────────
  Total: ≤ 900 ms  end-to-end (realistic target: 600-800 ms with fast hardware)

Usage:
  # Interactive mode (requires microphone + speakers)
  python pipeline.py --interactive

  # File mode (process a wav file)
  python pipeline.py --audio-file input.wav --output-dir out/

  # Text mode (skip STT, type your query)
  python pipeline.py --text "What is the capital of France?"

Environment variables:
  CARTESIA_API_KEY   — required for TTS
  ANTHROPIC_API_KEY  — required for LLM reasoning
"""

import argparse
import json
import logging
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


@dataclass
class TurnLatency:
    turn: int
    transcript: str
    response: str
    stt_ms: float
    llm_ms: float
    tts_ms: float
    tts_ttfa_ms: float   # time to first audio chunk (perceived latency)
    total_ms: float

    @property
    def perceived_latency_ms(self):
        """User hears first audio at: STT + LLM_TTFT + TTS_TTFA."""
        return self.stt_ms + self.llm_ms + self.tts_ttfa_ms


class VoicePipeline:
    def __init__(self, whisper_model: str = "openai/whisper-base",
                 output_dir: str | None = None, play_audio: bool = False):
        from stt import WhisperSTT
        from tts import CartesiaTTS
        from agent import get_agent

        self.stt = WhisperSTT(model_id=whisper_model)
        self.tts = CartesiaTTS()
        self.agent = get_agent()
        self.output_dir = Path(output_dir) if output_dir else None
        self.play = play_audio
        self._turn = 0
        self._history = []
        self._latencies: list[TurnLatency] = []

    def process_audio(self, audio: np.ndarray, sample_rate: int = 16_000) -> TurnLatency:
        """Process a single audio turn end-to-end."""
        self._turn += 1
        t_total_start = time.perf_counter()

        # ── STT ──────────────────────────────────────────────────────────────
        stt_seg = self.stt.transcribe(audio, sample_rate)
        log.info(f"[Turn {self._turn}] STT ({stt_seg.latency_ms:.0f} ms): '{stt_seg.text}'")

        # ── LangGraph (LLM) ───────────────────────────────────────────────────
        t_llm = time.perf_counter()
        state = self.agent.invoke({
            "messages": self._history,
            "transcript": stt_seg.text,
            "response_text": "",
            "hop_latencies": {"stt_ms": stt_seg.latency_ms},
        })
        llm_ms = (time.perf_counter() - t_llm) * 1000
        response_text = state["response_text"]
        self._history = state["messages"]   # carry conversation history forward
        log.info(f"[Turn {self._turn}] LLM ({llm_ms:.0f} ms): '{response_text}'")

        # ── TTS ───────────────────────────────────────────────────────────────
        t_tts = time.perf_counter()
        tts_result = self.tts.synthesize(response_text)
        tts_ms = (time.perf_counter() - t_tts) * 1000

        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.output_dir / f"turn_{self._turn:03d}.wav"
            from tts import save_audio
            save_audio(tts_result.audio_bytes, str(out_path), tts_result.sample_rate)

        if self.play:
            from tts import play_audio
            play_audio(tts_result.audio_bytes, tts_result.sample_rate)

        total_ms = (time.perf_counter() - t_total_start) * 1000
        lat = TurnLatency(
            turn=self._turn,
            transcript=stt_seg.text,
            response=response_text,
            stt_ms=round(stt_seg.latency_ms, 2),
            llm_ms=round(llm_ms, 2),
            tts_ms=round(tts_ms, 2),
            tts_ttfa_ms=round(tts_result.latency.ttfa_ms, 2),
            total_ms=round(total_ms, 2),
        )
        self._latencies.append(lat)
        self._print_latency(lat)
        return lat

    def process_text(self, text: str) -> TurnLatency:
        """Skip STT, inject text directly — for testing without a microphone."""
        self._turn += 1
        t_total_start = time.perf_counter()

        t_llm = time.perf_counter()
        state = self.agent.invoke({
            "messages": self._history,
            "transcript": text,
            "response_text": "",
            "hop_latencies": {"stt_ms": 0},
        })
        llm_ms = (time.perf_counter() - t_llm) * 1000
        response_text = state["response_text"]
        self._history = state["messages"]

        t_tts = time.perf_counter()
        tts_result = self.tts.synthesize(response_text)
        tts_ms = (time.perf_counter() - t_tts) * 1000

        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.output_dir / f"turn_{self._turn:03d}.wav"
            from tts import save_audio
            save_audio(tts_result.audio_bytes, str(out_path), tts_result.sample_rate)

        if self.play:
            from tts import play_audio
            play_audio(tts_result.audio_bytes, tts_result.sample_rate)

        total_ms = (time.perf_counter() - t_total_start) * 1000
        lat = TurnLatency(
            turn=self._turn,
            transcript=text,
            response=response_text,
            stt_ms=0.0,
            llm_ms=round(llm_ms, 2),
            tts_ms=round(tts_ms, 2),
            tts_ttfa_ms=round(tts_result.latency.ttfa_ms, 2),
            total_ms=round(total_ms, 2),
        )
        self._latencies.append(lat)
        self._print_latency(lat)
        return lat

    def _print_latency(self, lat: TurnLatency):
        print(f"\n{'─'*55}")
        print(f"  Turn {lat.turn}")
        print(f"  User: '{lat.transcript}'")
        print(f"  Agent: '{lat.response}'")
        print(f"{'─'*55}")
        print(f"  STT:             {lat.stt_ms:>7.1f} ms")
        print(f"  LLM:             {lat.llm_ms:>7.1f} ms")
        print(f"  TTS (total):     {lat.tts_ms:>7.1f} ms")
        print(f"  TTS (first audio):{lat.tts_ttfa_ms:>6.1f} ms")
        print(f"  ─────────────────────────────")
        print(f"  Perceived lag:   {lat.perceived_latency_ms:>7.1f} ms  (STT + LLM + TTS-TTFA)")
        print(f"  Total:           {lat.total_ms:>7.1f} ms")
        print(f"{'─'*55}\n")

    def summary(self) -> dict:
        if not self._latencies:
            return {}

        def pct(vals, p):
            s = sorted(vals)
            return s[int(len(s) * p / 100)]

        perceived = [l.perceived_latency_ms for l in self._latencies]
        totals = [l.total_ms for l in self._latencies]
        return {
            "n_turns": len(self._latencies),
            "perceived_latency_ms": {
                "p50": pct(perceived, 50), "p95": pct(perceived, 95),
            },
            "total_ms": {
                "p50": pct(totals, 50), "p95": pct(totals, 95),
            },
            "avg_stt_ms": sum(l.stt_ms for l in self._latencies) / len(self._latencies),
            "avg_llm_ms": sum(l.llm_ms for l in self._latencies) / len(self._latencies),
            "avg_tts_ms": sum(l.tts_ms for l in self._latencies) / len(self._latencies),
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--interactive", action="store_true", help="microphone input loop")
    mode.add_argument("--audio-file", help="process a WAV file")
    mode.add_argument("--text", help="inject text directly (skip STT)")
    parser.add_argument("--whisper-model", default="openai/whisper-base")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--play", action="store_true", help="play audio through speakers")
    parser.add_argument("--turns", type=int, default=5, help="number of turns in interactive mode")
    parser.add_argument("--summary-out", default=None)
    args = parser.parse_args()

    pipeline = VoicePipeline(
        whisper_model=args.whisper_model,
        output_dir=args.output_dir,
        play_audio=args.play,
    )

    if args.text:
        pipeline.process_text(args.text)

    elif args.audio_file:
        import soundfile as sf
        audio, sr = sf.read(args.audio_file, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        pipeline.process_audio(audio, sr)

    elif args.interactive:
        from stt import record_from_mic
        print(f"Interactive mode. Press Ctrl+C to stop. ({args.turns} turns max)")
        try:
            for _ in range(args.turns):
                audio = record_from_mic(duration_sec=5.0)
                pipeline.process_audio(audio)
        except KeyboardInterrupt:
            pass

    summary = pipeline.summary()
    print("\n=== Session Summary ===")
    print(json.dumps(summary, indent=2))

    if args.summary_out:
        Path(args.summary_out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
