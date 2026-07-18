"""
Span tracing for one user utterance's trip through the pipeline: mic + VAD
capture, STT, the LLM call, TTS synthesis. Not a general APM integration —
just enough structure to render a waterfall of where the time went for one
turn, attached to the existing per-turn metrics (ttfa_ms, latency_ms).

A Trace is created once per utterance (at VAD speech-onset for hands-free/
barge-in turns, or at handle_prompt() for a typed turn with no upstream
audio) and passed by reference through server.py -> session.py so spans
recorded far apart in the call graph land in the same trace without a
global registry. time.monotonic() throughout, independent of the
perf_counter()-based ttfa_ms/latency_ms clocks elsewhere in this codebase.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


@dataclass
class Span:
    name: str
    start_ms: float    # offset from the trace's t0, not wall-clock
    duration_ms: float
    meta: dict = field(default_factory=dict)


class Trace:
    """One instance per user utterance. t0 defaults to construction time but
    can be backdated to an earlier event (e.g. VAD speech-onset) so a span
    that already happened before the Trace object existed still lands at
    the correct offset. Thread-safe: spans are recorded from the WS receive
    loop, background asyncio tasks, and the STT executor's worker thread,
    all against the same Trace for one utterance."""

    def __init__(self, t0: float | None = None):
        self.t0 = t0 if t0 is not None else time.monotonic()
        self._lock = threading.Lock()
        self.spans: list[Span] = []

    def record(self, name: str, start: float, end: float, **meta) -> None:
        with self._lock:
            self.spans.append(Span(
                name=name,
                start_ms=(start - self.t0) * 1000,
                duration_ms=max(0.0, (end - start) * 1000),
                meta=meta,
            ))

    def span(self, name: str, **meta) -> "_SpanContext":
        """with trace.span("stt"): ... — records on exit, including on
        exceptions (a span that hit a timeout still shows up, at whatever
        duration it ran before raising)."""
        return _SpanContext(self, name, meta)

    def to_dict(self) -> dict:
        with self._lock:
            spans = sorted(self.spans, key=lambda s: s.start_ms)
            return {
                "spans": [
                    {"name": s.name, "start_ms": round(s.start_ms, 1),
                     "duration_ms": round(s.duration_ms, 1), **s.meta}
                    for s in spans
                ],
                "total_ms": round(max((s.start_ms + s.duration_ms for s in spans), default=0.0), 1),
            }


class _SpanContext:
    def __init__(self, trace: Trace, name: str, meta: dict):
        self._trace, self._name, self._meta = trace, name, meta
        self._t = 0.0

    def __enter__(self) -> "_SpanContext":
        self._t = time.monotonic()
        return self

    def __exit__(self, *exc) -> bool:
        self._trace.record(self._name, self._t, time.monotonic(), **self._meta)
        return False
