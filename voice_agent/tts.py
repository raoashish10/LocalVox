"""
Multi-model TTS with streaming + interruption support.

Three model tiers:
  kokoro    — 82MB  PyTorch/MPS, 24kHz, fastest on Apple Silicon
  piper     — 55MB  ONNX/CPU,    22kHz, lowest latency overall
  styletts2 — 300MB PyTorch,     24kHz, highest expressiveness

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
            {"id": "en_US-lessac-medium", "label": "Lessac (US)"},
            {"id": "en_GB-alan-medium",   "label": "Alan (GB)"},
            {"id": "en_US-ryan-high",     "label": "Ryan (US)"},
        ],
    ),
    "styletts2": ModelMeta(
        model_id="styletts2",
        label="StyleTTS2",
        size_mb=300,
        description="Style-transfer architecture, most expressive prosody",
        voices=[
            {"id": "default", "label": "Default"},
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
        # synthesize_stream_raw yields raw int16 PCM bytes directly
        for raw_bytes in voice_obj.synthesize_stream_raw(text):
            if stop_event and stop_event.is_set():
                return
            audio = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            yield audio


# ── StyleTTS2 ─────────────────────────────────────────────────────────────────

_styletts2_model = None
_styletts2_lock = threading.Lock()


def _get_styletts2():
    global _styletts2_model
    if _styletts2_model is None:
        with _styletts2_lock:
            if _styletts2_model is None:
                # PyTorch 2.6 changed weights_only default to True which breaks
                # older StyleTTS2 checkpoints — patch torch.load before importing
                import torch
                _orig_load = torch.load
                def _patched_load(*args, **kwargs):
                    kwargs.setdefault("weights_only", False)
                    return _orig_load(*args, **kwargs)
                torch.load = _patched_load
                try:
                    from styletts2.tts import StyleTTS2
                    stats = _load_stats["styletts2"]
                    log.info("Loading StyleTTS2…")
                    t0 = time.perf_counter()
                    _styletts2_model = StyleTTS2()
                    stats.load_ms = (time.perf_counter() - t0) * 1000
                    stats.loaded = True
                    log.info(f"StyleTTS2 loaded in {stats.load_ms:.0f}ms")
                finally:
                    torch.load = _orig_load  # restore immediately after load
    return _styletts2_model


class StyleTTS2Model(TTSModel):
    NATIVE_RATE = 24_000

    def _stream_native(self, text, voice, stop_event):
        model = _get_styletts2()
        audio = model.inference(
            text,
            output_sample_rate=self.NATIVE_RATE,
            diffusion_steps=5,
            embedding_scale=1,
        )
        audio = np.array(audio, dtype=np.float32)
        chunk_size = self.NATIVE_RATE // 10
        for i in range(0, len(audio), chunk_size):
            if stop_event and stop_event.is_set():
                return
            yield audio[i:i + chunk_size]


# ── registry ──────────────────────────────────────────────────────────────────

_model_instances: dict[str, TTSModel] = {
    "kokoro":    KokoroModel(),
    "piper":     PiperModel(),
    "styletts2": StyleTTS2Model(),
}


def get_model(model_id: str) -> TTSModel:
    if model_id not in _model_instances:
        raise ValueError(f"Unknown TTS model: {model_id!r}. Available: {list(_model_instances)}")
    return _model_instances[model_id]


def default_voice(model_id: str) -> str:
    voices = MODEL_META[model_id].voices
    return voices[0]["id"] if voices else "default"
