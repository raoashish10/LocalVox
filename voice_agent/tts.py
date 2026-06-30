"""
Text-to-speech via Kokoro (local, runs on MPS/CPU).

Supports true streaming — yields PCM chunks as Kokoro generates them
so the first audio plays before synthesis is complete.
Accepts a threading.Event stop_event for mid-sentence interruption.

Requires:
    pip install kokoro soundfile
"""

import io
import logging
import threading
import time
from dataclasses import dataclass
from typing import Generator

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 24000   # Kokoro native output rate

KOKORO_VOICES = [
    "af_heart",
    "am_michael",
    "bf_emma",
    "bm_george",
    "af_nova",
    "am_liam",
    "af_bella",
    "bm_lewis",
]

_pipeline = None
_pipeline_lock = threading.Lock()


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                from kokoro import KPipeline
                log.info("Loading Kokoro TTS model…")
                t0 = time.perf_counter()
                _pipeline = KPipeline(lang_code="a")
                log.info(f"Kokoro loaded in {(time.perf_counter()-t0)*1000:.0f}ms")
    return _pipeline


@dataclass
class TTSLatency:
    text_len: int
    ttfa_ms: float
    total_ms: float


@dataclass
class TTSResult:
    audio_bytes: bytes
    sample_rate: int
    latency: TTSLatency


class KokoroTTS:
    def __init__(self, voice: str = "af_heart", speed: float = 1.0):
        self.voice = voice
        self.speed = speed

    def stream(self, text: str,
               stop_event: threading.Event | None = None) -> Generator[bytes, None, None]:
        """
        Yield raw float32 PCM chunks (bytes) as Kokoro generates them.
        Stops early if stop_event is set — enables mid-sentence interruption.
        """
        pipe = _get_pipeline()
        t0 = time.perf_counter()
        first = True

        for result in pipe(text, voice=self.voice, speed=self.speed):
            if stop_event and stop_event.is_set():
                log.info(f"[{self.voice}] TTS interrupted")
                return

            audio: np.ndarray = result.output.audio.numpy().astype(np.float32)

            if first:
                ttfa = (time.perf_counter() - t0) * 1000
                log.info(f"[{self.voice}] TTFA {ttfa:.0f}ms")
                first = False

            yield audio.tobytes()   # raw float32 PCM

    def synthesize(self, text: str,
                   stop_event: threading.Event | None = None) -> TTSResult:
        """Collect all chunks — convenience wrapper used by pipeline.py."""
        t0 = time.perf_counter()
        ttfa_ms = None
        chunks = []

        for i, chunk in enumerate(self.stream(text, stop_event)):
            if ttfa_ms is None:
                ttfa_ms = (time.perf_counter() - t0) * 1000
            chunks.append(np.frombuffer(chunk, dtype=np.float32))

        total_ms = (time.perf_counter() - t0) * 1000
        audio = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)

        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, audio, SAMPLE_RATE, format="WAV", subtype="FLOAT")

        return TTSResult(
            audio_bytes=buf.getvalue(),
            sample_rate=SAMPLE_RATE,
            latency=TTSLatency(len(text), round(ttfa_ms or 0, 2), round(total_ms, 2)),
        )


def play_audio(audio_bytes: bytes, sample_rate: int = SAMPLE_RATE):
    import sounddevice as sd
    import soundfile as sf
    buf = io.BytesIO(audio_bytes)
    audio, sr = sf.read(buf, dtype="float32")
    sd.play(audio, samplerate=sr, blocking=True)


def save_audio(audio_bytes: bytes, path: str, sample_rate: int = SAMPLE_RATE):
    import soundfile as sf
    buf = io.BytesIO(audio_bytes)
    audio, sr = sf.read(buf, dtype="float32")
    sf.write(path, audio, sr)
