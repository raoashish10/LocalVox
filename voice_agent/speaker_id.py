"""
Speaker verification for session-scoped voice isolation ("voice lock").

The hands-free/barge-in mic is always open, which means it can just as
easily pick up a roommate, a TV, or someone else in the room as it can the
actual user — and unlike the hallucination gate (which filters out
Whisper inventing words from near-silence), that's a real utterance Whisper
will happily transcribe correctly. Filtering it requires knowing *who* is
speaking, not just *whether* someone is.

The fix: enroll a voiceprint from the session's first genuine utterance,
then compare every subsequent hands-free/barge-in utterance against it by
cosine similarity before acting on it. Non-matching speech never reaches
Whisper and never triggers a barge-in or a new turn.

Resemblyzer's VoiceEncoder is the small (~1.4M param) speaker-embedding
model behind Google's "Generalized End-to-End Loss for Speaker
Verification" (the "d-vector" approach) — it takes 16kHz mono audio (the
same rate VAD/Whisper already use in this app) and returns a 256-dim
embedding where cosine similarity between two embeddings approximates
same-speaker probability. Fast enough on CPU (~25ms/utterance after a
~1s warmup) to gate every utterance inline.

Buffers captured off mic_frame include the leading/trailing silence that
naturally surrounds VAD-detected speech (buffering starts at speech onset,
stops on a trailing-silence timeout) — embedding that silence alongside the
speech measurably dilutes the embedding and collapses same-speaker vs.
different-speaker separation (measured: same-speaker similarity dropped
from ~0.88 to ~0.94-with-more-silence while different-speaker similarity
rose from ~0.46 to ~0.57, nearly closing the gap). embed() runs
resemblyzer's own VAD-based trim_long_silences preprocessing first to
undo that.
"""

from __future__ import annotations

import logging
import threading

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
MIN_EMBED_SEC = 1.0   # measured against actual TTS'd short interjections ("Stop.",
                       # "Wait, no.") trimming down to ~0.75-0.9s of voiced audio — below
                       # this, treat it as unverifiable and fail open (see matches()) rather
                       # than embed noise and risk a false reject on a real short utterance
SIMILARITY_THRESHOLD = 0.60   # cosine similarity below this = "not the enrolled speaker".
                               # Originally 0.65, calibrated against synthesized same/different-
                               # speaker pairs (post-trim): same-speaker clustered ~0.85-0.87,
                               # different-speaker ~0.52-0.56. Real voices vary far more than
                               # the synthetic pairs — a live session was observed rejecting
                               # the genuinely-enrolled speaker ("speaker mismatch" on the same
                               # human minutes after enrollment), so this is nudged down per
                               # the original calibration note. Still above the measured
                               # different-speaker band; a false ACCEPT here costs an ignorable
                               # extra answer, while a false REJECT locks the real user out of
                               # their own session — err on the accept side.
ENROLL_UPDATE_RATE = 0.25   # each verified match nudges the stored voiceprint toward the
                             # new sample (exponential moving average) — the single
                             # first-utterance snapshot may be short/noisy, so the print
                             # keeps improving as the session goes on instead of staying
                             # frozen on whatever the first utterance happened to sound like

_encoder = None
_encoder_lock = threading.Lock()


def _get_encoder():
    global _encoder
    if _encoder is None:
        with _encoder_lock:
            if _encoder is None:
                from resemblyzer import VoiceEncoder
                log.info("Loading speaker-verification encoder…")
                _encoder = VoiceEncoder("cpu")
                log.info("Speaker-verification encoder ready")
    return _encoder


def embed(pcm_f32: np.ndarray) -> np.ndarray | None:
    """Compute a speaker embedding for a buffer of 16kHz mono float32 PCM.
    Trims silence first (see module docstring), then returns None if what's
    left is too short to embed reliably."""
    if len(pcm_f32) < SAMPLE_RATE * 0.1:
        return None
    try:
        from resemblyzer import preprocess_wav
        wav = preprocess_wav(pcm_f32, source_sr=SAMPLE_RATE)
    except Exception as e:
        log.warning(f"[speaker_id] preprocessing failed: {e}")
        return None
    if len(wav) < SAMPLE_RATE * MIN_EMBED_SEC:
        return None
    try:
        return _get_encoder().embed_utterance(wav)
    except Exception as e:
        log.warning(f"[speaker_id] embedding failed: {e}")
        return None


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def matches(enrolled: np.ndarray, candidate: np.ndarray | None) -> bool:
    """True if `candidate` should be treated as the enrolled speaker. Fails
    open (treated as a match) when `candidate` is None — not enough audio
    to verify reliably — rather than silently locking the real user out on
    every short utterance."""
    if candidate is None:
        return True
    return similarity(enrolled, candidate) >= SIMILARITY_THRESHOLD


def update(enrolled: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Nudge the enrolled voiceprint toward a newly-verified sample."""
    blended = (1 - ENROLL_UPDATE_RATE) * enrolled + ENROLL_UPDATE_RATE * candidate
    return blended / (np.linalg.norm(blended) + 1e-9)
