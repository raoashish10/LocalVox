"""
Text-to-speech via Cartesia's streaming TTS API.

Cartesia streams audio chunks as they are synthesized, allowing the first
audio chunk to arrive before the full sentence is generated — critical for
sub-500 ms perceived latency.

Requires:
    pip install cartesia sounddevice
    export CARTESIA_API_KEY=your_key_here
"""

import asyncio
import io
import logging
import os
import time
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

CARTESIA_API_KEY = os.environ.get("CARTESIA_API_KEY", "")
DEFAULT_VOICE_ID = "a0e99841-438c-4a64-b679-ae501e7d6091"   # "Barbershop Man" — change freely
DEFAULT_MODEL = "sonic-2"
DEFAULT_SAMPLE_RATE = 44100
DEFAULT_ENCODING = "pcm_f32le"


@dataclass
class TTSLatency:
    text_len: int
    ttfa_ms: float    # time-to-first-audio-chunk
    total_ms: float
    chunks: int
    bytes_generated: int


@dataclass
class TTSResult:
    audio_bytes: bytes
    sample_rate: int
    encoding: str
    latency: TTSLatency


class CartesiaTTS:
    """Streaming TTS client wrapping Cartesia's SDK."""

    def __init__(self, api_key: str = CARTESIA_API_KEY,
                 voice_id: str = DEFAULT_VOICE_ID,
                 model: str = DEFAULT_MODEL):
        if not api_key:
            raise ValueError("CARTESIA_API_KEY environment variable not set")
        try:
            from cartesia import Cartesia
            self._client = Cartesia(api_key=api_key)
        except ImportError:
            raise ImportError("pip install cartesia")
        self.voice_id = voice_id
        self.model = model

    def synthesize(self, text: str, sample_rate: int = DEFAULT_SAMPLE_RATE) -> TTSResult:
        """
        Synthesize text to audio, streaming chunks internally and collecting them.
        Returns the full audio once complete, with latency breakdown.
        """
        t_start = time.perf_counter()
        ttfa_ms = None
        chunks = []
        total_bytes = 0

        stream = self._client.tts.sse(
            model_id=self.model,
            transcript=text,
            voice={"id": self.voice_id, "experimental_controls": {"speed": "normal"}},
            output_format={
                "container": "raw",
                "encoding": DEFAULT_ENCODING,
                "sample_rate": sample_rate,
            },
            stream=True,
        )

        for event in stream:
            if hasattr(event, "audio") and event.audio:
                if ttfa_ms is None:
                    ttfa_ms = (time.perf_counter() - t_start) * 1000
                chunks.append(event.audio)
                total_bytes += len(event.audio)

        total_ms = (time.perf_counter() - t_start) * 1000
        audio = b"".join(chunks)

        latency = TTSLatency(
            text_len=len(text),
            ttfa_ms=round(ttfa_ms or 0, 2),
            total_ms=round(total_ms, 2),
            chunks=len(chunks),
            bytes_generated=total_bytes,
        )
        log.info(f"TTS: '{text[:50]}…'  |  ttfa={latency.ttfa_ms:.0f}ms  total={latency.total_ms:.0f}ms  "
                 f"{total_bytes/1024:.1f} KB")
        return TTSResult(audio, sample_rate, DEFAULT_ENCODING, latency)

    async def synthesize_stream(self, text: str,
                                sample_rate: int = DEFAULT_SAMPLE_RATE):
        """
        Async generator: yield audio chunks as they arrive from Cartesia.
        Use this for real-time playback — don't wait for the full synthesis.
        """
        t_start = time.perf_counter()
        loop = asyncio.get_event_loop()

        def _iter():
            return self._client.tts.sse(
                model_id=self.model,
                transcript=text,
                voice={"id": self.voice_id},
                output_format={
                    "container": "raw",
                    "encoding": DEFAULT_ENCODING,
                    "sample_rate": sample_rate,
                },
                stream=True,
            )

        first = True
        for event in await loop.run_in_executor(None, _iter):
            if hasattr(event, "audio") and event.audio:
                if first:
                    ttfa = (time.perf_counter() - t_start) * 1000
                    log.debug(f"TTS first chunk: {ttfa:.0f} ms")
                    first = False
                yield event.audio


def play_audio(audio_bytes: bytes, sample_rate: int = DEFAULT_SAMPLE_RATE,
               encoding: str = DEFAULT_ENCODING):
    """Play raw PCM audio. Requires sounddevice + numpy."""
    import numpy as np
    import sounddevice as sd

    audio = np.frombuffer(audio_bytes, dtype=np.float32)
    sd.play(audio, samplerate=sample_rate, blocking=True)


def save_audio(audio_bytes: bytes, path: str,
               sample_rate: int = DEFAULT_SAMPLE_RATE,
               encoding: str = DEFAULT_ENCODING):
    """Save raw PCM to WAV. Requires soundfile."""
    import numpy as np
    import soundfile as sf

    audio = np.frombuffer(audio_bytes, dtype=np.float32)
    sf.write(path, audio, sample_rate)
    log.info(f"Saved audio → {path}  ({len(audio_bytes)/1024:.1f} KB)")
