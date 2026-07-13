"""
Orchestrator: parses free-form user text/voice into a structured session spec.

Claude extracts:
  - A list of agents (name + persona)
  - A topic/question for them to discuss

Example input:
  "Create a skeptic and an optimist and have them debate AI safety"

Example output:
  {
    "agents": [
      {"name": "Skeptic", "persona": "You are a rigorous skeptic..."},
      {"name": "Optimist", "persona": "You are an enthusiastic optimist..."}
    ],
    "topic": "AI safety"
  }
"""

import json
import logging
import os

log = logging.getLogger(__name__)

CLAUDE_MODEL = "claude-haiku-4-5-20251001"

PARSE_SYSTEM = """
You are a session planner for a multi-agent voice platform.

Given a user's request, extract a JSON object with:
- "agents": array of agent objects, each with:
    - "name": short display name (1-2 words)
    - "persona": 2-3 sentence system prompt describing the agent's personality
      and speaking style. Written in second person ("You are...").
      Keep responses concise for voice — 1-2 sentences max per turn.
- "topic": the subject or task (one sentence)

Rules:
- Agents are GENERAL-PURPOSE — they can discuss any topic, answer questions,
  share opinions, search the web, check weather, do math, or help with anything.
  Do NOT write personas that restrict the agent to a narrow domain (e.g. do NOT
  say "you only handle orders" or "you focus on customer accounts"). Write personas
  about personality and tone, not about what topics the agent is allowed to discuss.
- Create ONLY the agents the user explicitly asks for. Do NOT invent counterpart
  agents (e.g. no Customer, no User, no Client when a "support agent" is requested).
- If the user asks for multiple agents, create exactly that many with distinct, vivid personas.
- Maximum 4 agents.
- Always return valid JSON only — no markdown, no explanation.
"""


def parse_session(user_text: str) -> dict:
    """
    Parse user intent into a session spec dict.
    Returns {"agents": [...], "topic": "..."}
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY not set")

    from anthropic import Anthropic
    client = Anthropic(api_key=api_key)

    resp = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=512,
        system=PARSE_SYSTEM,
        messages=[{"role": "user", "content": user_text}],
    )

    raw = resp.content[0].text.strip()
    log.info(f"Orchestrator raw: {raw}")

    try:
        spec = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: extract JSON block if Claude wrapped it
        import re
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            spec = json.loads(match.group())
        else:
            raise ValueError(f"Orchestrator returned non-JSON: {raw}")

    return spec
