"""
AgentConfig dataclass and factory for spinning up named voice agents.
Each agent gets a unique Kokoro voice from the pool.
"""

from __future__ import annotations
import uuid
from dataclasses import dataclass, field

# Kokoro voice pool — local TTS, no API key needed
# af_* = American female, am_* = American male, bf_* = British female, bm_* = British male
VOICE_POOL = [
    {"id": "af_heart",   "label": "Heart"},
    {"id": "am_michael", "label": "Michael"},
    {"id": "bf_emma",    "label": "Emma"},
    {"id": "bm_george",  "label": "George"},
    {"id": "af_nova",    "label": "Nova"},
    {"id": "am_liam",    "label": "Liam"},
]

AGENT_COLORS = ["#6366f1", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#ec4899"]


@dataclass
class AgentConfig:
    name: str
    persona: str
    voice_id: str
    voice_label: str
    color: str
    agent_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])


def create_agents(definitions: list[dict]) -> list[AgentConfig]:
    agents = []
    for i, defn in enumerate(definitions):
        voice = VOICE_POOL[i % len(VOICE_POOL)]
        agents.append(AgentConfig(
            name=defn["name"],
            persona=defn["persona"],
            voice_id=voice["id"],
            voice_label=voice["label"],
            color=AGENT_COLORS[i % len(AGENT_COLORS)],
        ))
    return agents
