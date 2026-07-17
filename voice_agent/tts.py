"""
Multi-model TTS with streaming + interruption support.

Two model tiers:
  kokoro    — 82MB  PyTorch/MPS, 24kHz, fastest on Apple Silicon
  piper     — 55MB  ONNX/CPU,    22kHz, lowest latency overall

All models:
  - Lazy-loaded on first use (singleton), load time tracked
  - stream() yields raw float32 PCM at OUTPUT_SAMPLE_RATE=24000
  - Honour stop_event for mid-sentence interruption
  - Resample internally so the frontend always gets 24kHz
"""

from __future__ import annotations

import io
import logging
import os
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generator

import numpy as np

log = logging.getLogger(__name__)

OUTPUT_SAMPLE_RATE = 24_000   # everything normalised to 24kHz for the frontend

# Cartesia Sonic (cloud TTS) — a pluggable industry-standard backend alongside
# the local Kokoro/Piper models, for benchmarking local vs. cloud. Only usable
# when CARTESIA_API_KEY is set; the voice id is configurable via CARTESIA_VOICE_ID.
CARTESIA_MODEL_ID = "sonic-2"
CARTESIA_DEFAULT_VOICE = os.getenv("CARTESIA_VOICE_ID", "a0e99841-438c-4a64-b679-ae501e7d6091")
CLOUD_TTS_MODELS = {"cartesia"}   # skipped in local warmup (no local weights; a cloud call)


# ── model metadata (shown in UI) ─────────────────────────────────────────────

@dataclass
class ModelMeta:
    model_id: str
    label: str
    size_mb: int
    description: str
    voices: list[dict]


MODEL_META: dict[str, ModelMeta] = {
    "kokoro": ModelMeta(
        model_id="kokoro",
        label="Kokoro 82M",
        size_mb=82,
        description="Fast PyTorch model, MPS-accelerated on Apple Silicon",
        voices=[
            {"id": "af_heart",   "label": "Heart"},
            {"id": "am_michael", "label": "Michael"},
            {"id": "bf_emma",    "label": "Emma"},
            {"id": "bm_george",  "label": "George"},
            {"id": "af_nova",    "label": "Nova"},
            {"id": "am_liam",    "label": "Liam"},
        ],
    ),
    "piper": ModelMeta(
        model_id="piper",
        label="Piper ONNX",
        size_mb=55,
        description="Tiny ONNX model, CPU-optimised, lowest TTFA",
        voices=[
            {"id": "en_US-ryan-high",     "label": "Ryan (US)"},
            {"id": "en_US-lessac-medium", "label": "Lessac (US)"},
            {"id": "en_GB-alan-medium",   "label": "Alan (GB)"},
        ],
    ),
    "cartesia": ModelMeta(
        model_id="cartesia",
        label="Cartesia Sonic (cloud)",
        size_mb=0,
        description="Industry-standard cloud TTS, ~90ms real-time. Needs CARTESIA_API_KEY.",
        voices=[
            {"id": CARTESIA_DEFAULT_VOICE, "label": "Sonic"},
        ],
    ),
}


# ── load-time tracking ────────────────────────────────────────────────────────

@dataclass
class LoadStats:
    loaded: bool = False
    load_ms: float = 0.0


_load_stats: dict[str, LoadStats] = {k: LoadStats() for k in MODEL_META}
_load_locks: dict[str, threading.Lock] = {k: threading.Lock() for k in MODEL_META}


def get_load_stats(model_id: str) -> LoadStats:
    return _load_stats.get(model_id, LoadStats())


# ── base class ────────────────────────────────────────────────────────────────

class TTSModel(ABC):
    NATIVE_RATE: int = OUTPUT_SAMPLE_RATE

    @abstractmethod
    def _stream_native(self, text: str, voice: str,
                       stop_event: threading.Event | None) -> Generator[np.ndarray, None, None]:
        """Yield float32 numpy arrays at NATIVE_RATE."""

    def stream(self, text: str, voice: str,
               stop_event: threading.Event | None = None) -> Generator[bytes, None, None]:
        """Yield float32 PCM bytes at OUTPUT_SAMPLE_RATE."""
        for chunk in self._stream_native(text, voice, stop_event):
            if stop_event and stop_event.is_set():
                return
            if self.NATIVE_RATE != OUTPUT_SAMPLE_RATE:
                chunk = _resample(chunk, self.NATIVE_RATE, OUTPUT_SAMPLE_RATE)
            yield chunk.tobytes()


def _resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    import librosa
    return librosa.resample(audio, orig_sr=src_rate, target_sr=dst_rate)


# ── Kokoro ────────────────────────────────────────────────────────────────────

_kokoro_pipeline = None
_kokoro_lock = threading.Lock()


def _get_kokoro():
    global _kokoro_pipeline
    if _kokoro_pipeline is None:
        with _kokoro_lock:
            if _kokoro_pipeline is None:
                from kokoro import KPipeline
                stats = _load_stats["kokoro"]
                log.info("Loading Kokoro…")
                t0 = time.perf_counter()
                _kokoro_pipeline = KPipeline(lang_code="a")
                stats.load_ms = (time.perf_counter() - t0) * 1000
                stats.loaded = True
                log.info(f"Kokoro loaded in {stats.load_ms:.0f}ms")
    return _kokoro_pipeline


class KokoroModel(TTSModel):
    NATIVE_RATE = 24_000

    def _stream_native(self, text, voice, stop_event):
        pipe = _get_kokoro()
        for result in pipe(text, voice=voice, speed=1.0):
            if stop_event and stop_event.is_set():
                return
            yield result.output.audio.numpy().astype(np.float32)


# ── Piper ─────────────────────────────────────────────────────────────────────

_piper_voices: dict[str, object] = {}
_piper_voice_lock = threading.Lock()
_PIPER_MODELS_DIR = os.path.join(os.path.dirname(__file__), "piper_models")


def _get_piper_voice(voice_id: str):
    if voice_id not in _piper_voices:
        with _piper_voice_lock:
            if voice_id not in _piper_voices:
                from piper import PiperVoice
                from huggingface_hub import hf_hub_download
                import pathlib

                models_dir = pathlib.Path(_PIPER_MODELS_DIR)
                models_dir.mkdir(exist_ok=True)

                # voice_id format: "en_US-lessac-medium"
                parts = voice_id.split("-")
                lang_code = parts[0]                        # "en_US" or "en_GB"
                lang_family = lang_code.split("_")[0]       # "en"
                lang2 = f"{lang_family}/{lang_code}"        # "en/en_US" or "en/en_GB"
                name = parts[1]                             # "lessac"
                quality = parts[2]                          # "medium"
                hf_prefix = f"{lang2}/{name}/{quality}/{voice_id}"

                onnx_local   = models_dir / f"{voice_id}.onnx"
                config_local = models_dir / f"{voice_id}.onnx.json"

                stats = _load_stats["piper"]
                t0 = time.perf_counter()

                if not onnx_local.exists():
                    log.info(f"Downloading Piper voice {voice_id}…")
                    dl_onnx = hf_hub_download(
                        repo_id="rhasspy/piper-voices",
                        filename=f"{hf_prefix}.onnx",
                        local_dir=str(models_dir),
                        local_dir_use_symlinks=False,
                    )
                    dl_cfg = hf_hub_download(
                        repo_id="rhasspy/piper-voices",
                        filename=f"{hf_prefix}.onnx.json",
                        local_dir=str(models_dir),
                        local_dir_use_symlinks=False,
                    )
                    import shutil
                    shutil.copy(dl_onnx, str(onnx_local))
                    shutil.copy(dl_cfg,  str(config_local))

                log.info(f"Loading Piper voice {voice_id}…")
                voice_obj = PiperVoice.load(str(onnx_local), config_path=str(config_local))
                elapsed = (time.perf_counter() - t0) * 1000

                if not stats.loaded:
                    stats.load_ms = elapsed
                    stats.loaded = True

                _piper_voices[voice_id] = voice_obj
                log.info(f"Piper {voice_id} ready in {elapsed:.0f}ms")

    return _piper_voices[voice_id]


class PiperModel(TTSModel):
    NATIVE_RATE = 22_050

    def _stream_native(self, text, voice, stop_event):
        voice_obj = _get_piper_voice(voice)
        for chunk in voice_obj.synthesize(text):
            if stop_event and stop_event.is_set():
                return
            yield chunk.audio_float_array.astype(np.float32)


# ── Cartesia Sonic (cloud) ──────────────────────────────────────────────────────

_cartesia_client = None
_cartesia_lock = threading.Lock()


def _get_cartesia():
    global _cartesia_client
    if _cartesia_client is None:
        with _cartesia_lock:
            if _cartesia_client is None:
                key = os.environ.get("CARTESIA_API_KEY", "")
                if not key:
                    raise RuntimeError("CARTESIA_API_KEY not set — cannot use the Cartesia TTS backend")
                from cartesia import Cartesia
                stats = _load_stats["cartesia"]
                t0 = time.perf_counter()
                _cartesia_client = Cartesia(api_key=key)
                stats.load_ms = (time.perf_counter() - t0) * 1000
                stats.loaded = True
                log.info(f"Cartesia client ready in {stats.load_ms:.0f}ms")
    return _cartesia_client


class CartesiaModel(TTSModel):
    NATIVE_RATE = 24_000   # request raw f32 PCM at 24kHz — matches OUTPUT_SAMPLE_RATE, no resample

    def _stream_native(self, text, voice, stop_event):
        client = _get_cartesia()
        # tts.bytes() BUFFERS THE ENTIRE SYNTHESIS before returning anything —
        # measured 3.9s to first (and only) chunk for a two-sentence paragraph,
        # which defeats the entire reason to use Cartesia (Sonic's real selling
        # point is ~90ms streaming latency) and would make TTFA look artificially
        # terrible. tts.sse() is the actual incremental endpoint: each `chunk`
        # event carries raw PCM bytes in `.audio` as soon as that slice is ready
        # (measured ~300ms to first event). The final event is a distinct
        # TTSSSEDoneEvent with no `.audio` field, so gate on event.type == "chunk".
        #
        # MUST use the SDK's `with` support (context manager -> .close() ->
        # response.close()) rather than plain `for event in client.tts.sse(...)`.
        # The Stream object does `self._iterator = self.__stream__()` — a
        # bound-method generator whose frame holds a reference back to `self`,
        # i.e. a genuine reference cycle. Breaking out of a bare `for` loop early
        # (via `return` on stop_event) only drops the loop's OWN reference; the
        # cycle keeps the object (and its open httpx connection) alive until
        # Python's cyclic GC eventually runs, which is not deterministic or
        # immediate — measured zero close() calls even ms after an early return.
        # On barge-in this would leave Cartesia's server generating and pushing
        # audio into a socket nobody is reading, for an unbounded stretch of
        # wall-clock time. `with` calls close() deterministically the instant we
        # exit the block, for every exit path (return, break, or exception).
        with client.tts.sse(
            model_id=CARTESIA_MODEL_ID,
            transcript=text,
            voice={"mode": "id", "id": voice},
            output_format={"container": "raw", "encoding": "pcm_f32le", "sample_rate": self.NATIVE_RATE},
        ) as stream:
            for event in stream:
                if stop_event and stop_event.is_set():
                    return
                if event.type != "chunk" or not event.audio:
                    continue
                arr = np.frombuffer(event.audio, dtype="<f4")
                if len(arr):
                    yield arr


# ── registry ──────────────────────────────────────────────────────────────────

_model_instances: dict[str, TTSModel] = {
    "kokoro":    KokoroModel(),
    "piper":     PiperModel(),
    "cartesia":  CartesiaModel(),
}


def get_model(model_id: str) -> TTSModel:
    if model_id not in _model_instances:
        raise ValueError(f"Unknown TTS model: {model_id!r}. Available: {list(_model_instances)}")
    return _model_instances[model_id]


def default_voice(model_id: str) -> str:
    voices = MODEL_META[model_id].voices
    return voices[0]["id"] if voices else "default"
