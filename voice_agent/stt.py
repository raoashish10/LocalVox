"""
Speech-to-text using OpenAI Whisper via HuggingFace transformers.
Supports both file-based transcription and streaming microphone input.

Requires:
    pip install transformers sounddevice soundfile numpy
    (Cartesia Whisper API alternatively: set STT_PROVIDER=cartesia)
"""

import io
import time
import logging
from dataclasses import dataclass
from typing import Generator

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

log = logging.getLogger(__name__)

WHISPER_MODEL = "openai/whisper-base"   # swap to whisper-small / medium for better accuracy
SAMPLE_RATE = 16_000
CHUNK_DURATION = 0.5     # seconds per VAD chunk


@dataclass
class TranscriptSegment:
    text: str
    start_ms: float
    end_ms: float
    latency_ms: float   # time from audio end to transcript available


class WhisperSTT:
    """Wrapper around HuggingFace Whisper pipeline with latency tracking."""

    def __init__(self, model_id: str = WHISPER_MODEL, device: str | None = None):
        self.device = device or (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        dtype = torch.float16 if self.device != "cpu" else torch.float32

        log.info(f"Loading Whisper ({model_id}) on {self.device}…")
        t0 = time.perf_counter()
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id, torch_dtype=dtype, low_cpu_mem_usage=True
        ).to(self.device)
        processor = AutoProcessor.from_pretrained(model_id)
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            torch_dtype=dtype,
            device=self.device,
            return_timestamps=True,
        )
        log.info(f"Whisper loaded in {(time.perf_counter()-t0)*1000:.0f} ms")

    def transcribe(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> TranscriptSegment:
        """
        Transcribe a numpy array of float32 audio samples.
        Returns a TranscriptSegment with latency measurement.
        """
        audio_duration_ms = len(audio) / sample_rate * 1000
        t_start = time.perf_counter()
        result = self.pipe({"array": audio.astype(np.float32), "sampling_rate": sample_rate})
        latency_ms = (time.perf_counter() - t_start) * 1000

        text = result["text"].strip()
        log.debug(f"STT: '{text[:60]}…'  |  audio={audio_duration_ms:.0f}ms  latency={latency_ms:.0f}ms")
        return TranscriptSegment(
            text=text,
            start_ms=0.0,
            end_ms=audio_duration_ms,
            latency_ms=latency_ms,
        )

    def transcribe_file(self, path: str) -> TranscriptSegment:
        import soundfile as sf
        audio, sr = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)   # mono
        return self.transcribe(audio, sr)

    def transcribe_stream(self, chunk_iter) -> Generator[TranscriptSegment, None, None]:
        """
        Transcribe a stream of audio chunks, yielding segments as they complete.
        chunk_iter: iterable of (np.ndarray, sample_rate) tuples
        """
        buffer = np.array([], dtype=np.float32)
        for chunk, sr in chunk_iter:
            buffer = np.concatenate([buffer, chunk])
            # Simple VAD: emit when we have enough silence
            # In production, use webrtcvad or silero-vad
            if len(buffer) / sr >= CHUNK_DURATION:
                yield self.transcribe(buffer, sr)
                buffer = np.array([], dtype=np.float32)
        if len(buffer) > 0:
            yield self.transcribe(buffer, SAMPLE_RATE)


def record_from_mic(duration_sec: float = 5.0) -> np.ndarray:
    """Record audio from the default microphone. Requires sounddevice."""
    import sounddevice as sd
    log.info(f"Recording {duration_sec}s from microphone…")
    audio = sd.rec(
        int(duration_sec * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    return audio.squeeze()
