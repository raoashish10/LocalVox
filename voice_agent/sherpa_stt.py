"""sherpa-onnx zipformer transducer STT with per-utterance keyword biasing.

Replaces the Parakeet backend. Parakeet (parakeet-mlx) had no decode-time
biasing, so branded/out-of-vocabulary terms in a session's vocab ("BruxZir")
were mis-transcribed and only a weak post-hoc fuzzy correction could try to
rescue them — it failed 0/3 on live "BruxZir" attempts. This transducer supports
*hotwords* via modified_beam_search: the session vocab is boosted at decode time,
so the recognizer produces the right token sequence at the source (validated:
"...THE BROOKS ZERO PRODUCTS" → "...THE BRUXZIR PRODUCTS" once BRUXZIR is a
hotword). It stays a fast, local, hallucination-resistant transducer — measured
~40ms per utterance on this M2 (int8), well under the Whisper CPU path.

Model: sherpa-onnx GigaSpeech zipformer (int8), auto-downloaded on first use like
the Piper voices. Two model-specific quirks the caller must handle (see
server.py's _transcribe_zipformer): output is ALL-CAPS with no punctuation, and
it can emit a single filler token ("AND"/"UM") on pure silence.
"""

import logging
import pathlib
import tarfile
import threading
import time
import urllib.request

log = logging.getLogger(__name__)

_MODEL_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
              "sherpa-onnx-zipformer-gigaspeech-2023-12-12.tar.bz2")
_MODEL_NAME = "sherpa-onnx-zipformer-gigaspeech-2023-12-12"
_MODEL_DIR = pathlib.Path(__file__).parent / "sherpa_models"

# Boost applied to hotword token paths. Tuned on real audio: below ~4 an OOV term
# is only partially recovered ("BRUX ZERO"); 4 recovers it fully ("BRUXZIR")
# without visibly hurting non-hotword words.
HOTWORDS_SCORE = 4.0
# Beam width. The DEFAULT of 4 is too narrow once a session has more than ~2
# hotwords: they compete for beam slots and the boosted OOV path gets pruned
# before it completes (reproduced — the full vocab silently reverted "BRUXZIR"
# back to "BRUX ZERO" at beam 4). 16 recovers it with a 21-term vocab and costs
# only ~8ms over the minimum viable 8.
MAX_ACTIVE_PATHS = 16

_recognizer = None
_lock = threading.Lock()


def _download_model(model_path: pathlib.Path) -> None:
    _MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tarball = _MODEL_DIR / "model.tar.bz2"
    log.info("Downloading sherpa-onnx zipformer model (~296MB, first use only)…")
    urllib.request.urlretrieve(_MODEL_URL, tarball)
    with tarfile.open(tarball, "r:bz2") as t:
        t.extractall(_MODEL_DIR)
    tarball.unlink()


def _ensure_bpe_vocab(model_path: pathlib.Path) -> None:
    """sherpa needs the BPE vocab as text ("token score" per line) to tokenize
    hotwords; the model ships only the binary sentencepiece model, so derive it."""
    vocab = model_path / "bpe.vocab"
    if vocab.exists():
        return
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(model_path / "bpe.model"))
    with open(vocab, "w") as f:
        for i in range(sp.get_piece_size()):
            f.write(f"{sp.id_to_piece(i)} {sp.get_score(i)}\n")


def get_recognizer():
    """Load (downloading on first use) the offline recognizer, cached process-wide.
    onnxruntime is thread-safe, so unlike the MLX Parakeet path this has no
    thread-pinning requirement — one recognizer serves every executor call."""
    global _recognizer
    if _recognizer is None:
        with _lock:
            if _recognizer is None:
                import sherpa_onnx
                model_path = _MODEL_DIR / _MODEL_NAME
                if not (model_path / "tokens.txt").exists():
                    _download_model(model_path)
                _ensure_bpe_vocab(model_path)
                log.info("Loading sherpa-onnx zipformer…")
                t0 = time.perf_counter()
                _recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                    encoder=str(model_path / "encoder-epoch-30-avg-1.int8.onnx"),
                    decoder=str(model_path / "decoder-epoch-30-avg-1.int8.onnx"),
                    joiner=str(model_path / "joiner-epoch-30-avg-1.int8.onnx"),
                    tokens=str(model_path / "tokens.txt"),
                    num_threads=4,
                    decoding_method="modified_beam_search",   # required for hotwords
                    modeling_unit="bpe",
                    bpe_vocab=str(model_path / "bpe.vocab"),
                    hotwords_score=HOTWORDS_SCORE,
                    max_active_paths=MAX_ACTIVE_PATHS,
                )
                log.info(f"sherpa-onnx zipformer loaded in {(time.perf_counter()-t0)*1000:.0f}ms")
    return _recognizer


def transcribe(audio, hotwords: str = "") -> str:
    """Transcribe 16kHz float32 mono. ``hotwords`` is newline-separated UPPERCASE
    phrases (the GigaSpeech model's vocabulary is uppercase, so hotwords must be
    too for their BPE tokens to match the acoustic paths). Returns the raw
    recognizer text — ALL-CAPS, no punctuation; the caller formats + gates it."""
    rec = get_recognizer()
    stream = rec.create_stream(hotwords=hotwords) if hotwords else rec.create_stream()
    stream.accept_waveform(16000, audio)
    rec.decode_stream(stream)
    return stream.result.text.strip()
