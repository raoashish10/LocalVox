"""
AgentConfig dataclass and factory for spinning up named voice agents.
Each agent gets a unique Cartesia voice from the pool.
"""

from __future__ import annotations
import uuid
from dataclasses import dataclass, field

# Cartesia voice pool — distinct voices for multi-agent conversations.
# Swap IDs freely from https://play.cartesia.ai/voices
VOICE_POOL = [
    {"id": "a0e99841-438c-4a64-b679-ae501e7d6091", "label": "Barbershop Man"},
    {"id": "79a125e8-cd45-4c13-8a67-188112f4dd22", "label": "British Lady"},
    {"id": "b7d50908-b17c-442d-ad8d-810c63997f86", "label": "California Girl"},
    {"id": "f114a467-c40a-4db8-bc26-764bd063e1a5", "label": "Classy British Man"},
    {"id": "41534e16-2966-4c6b-9670-111411def906", "label": "Southern Man"},
    {"id": "c45bc5ec-dc68-4feb-8829-6ac3fd36474d", "label": "Midwestern Woman"},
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
    """
    Build AgentConfig list from orchestrator-parsed definitions.
    definitions: [{"name": "Skeptic", "persona": "You are a..."}, ...]
    """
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
