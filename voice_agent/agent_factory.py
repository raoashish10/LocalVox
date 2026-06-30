"""
AgentConfig dataclass and factory for spinning up named voice agents.
Each agent gets a voice and TTS model assigned at session creation.
"""

from __future__ import annotations
import uuid
from dataclasses import dataclass, field

from tts import MODEL_META, default_voice

# Default voice pool (Kokoro voices, rotated across agents)
_KOKORO_VOICE_POOL = [
    {"id": "af_heart",   "label": "Heart"},
    {"id": "am_michael", "label": "Michael"},
    {"id": "bf_emma",    "label": "Emma"},
    {"id": "bm_george",  "label": "George"},
    {"id": "af_nova",    "label": "Nova"},
    {"id": "am_liam",    "label": "Liam"},
]

# Default model pool — rotate across agents so demo shows variety
_MODEL_POOL = ["kokoro", "piper", "styletts2"]

AGENT_COLORS = ["#6366f1", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#ec4899"]


@dataclass
class AgentConfig:
    name: str
    persona: str
    voice_id: str
    voice_label: str
    model_id: str
    color: str
    agent_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    @property
    def model_label(self) -> str:
        return MODEL_META[self.model_id].label if self.model_id in MODEL_META else self.model_id

    @property
    def model_size_mb(self) -> int:
        return MODEL_META[self.model_id].size_mb if self.model_id in MODEL_META else 0


def create_agents(definitions: list[dict]) -> list[AgentConfig]:
    agents = []
    for i, defn in enumerate(definitions):
        model_id = defn.get("model_id") or _MODEL_POOL[i % len(_MODEL_POOL)]
        voice_id = defn.get("voice_id") or _pick_voice(model_id, i)
        voice_label = _voice_label(model_id, voice_id)
        agents.append(AgentConfig(
            name=defn["name"],
            persona=defn["persona"],
            voice_id=voice_id,
            voice_label=voice_label,
            model_id=model_id,
            color=AGENT_COLORS[i % len(AGENT_COLORS)],
        ))
    return agents


def _pick_voice(model_id: str, index: int) -> str:
    if model_id == "kokoro":
        return _KOKORO_VOICE_POOL[index % len(_KOKORO_VOICE_POOL)]["id"]
    meta = MODEL_META.get(model_id)
    if meta and meta.voices:
        return meta.voices[index % len(meta.voices)]["id"]
    return default_voice(model_id)


def _voice_label(model_id: str, voice_id: str) -> str:
    meta = MODEL_META.get(model_id)
    if not meta:
        return voice_id
    for v in meta.voices:
        if v["id"] == voice_id:
            return v["label"]
    return voice_id
