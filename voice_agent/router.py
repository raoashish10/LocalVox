"""
LLM router: given a user prompt and a list of AgentConfig objects,
Claude decides which agents are relevant and should respond.

Returns a list of {"agent_id": ..., "reason": ...} dicts.
Returns an empty list if no agent is relevant.
"""

import json
import logging
import os
import re

from agent_factory import AgentConfig

log = logging.getLogger(__name__)

CLAUDE_MODEL = "claude-haiku-4-5-20251001"

ROUTER_SYSTEM = """
You are a routing engine for a multi-agent platform.

You will be given:
1. A list of available agents, each with an id, name, and persona summary
2. A user prompt

Your job: decide which agents should respond. Be selective but never return [].

Rules:
- Greetings or address to all ("hello all", "hey everyone", "what do you all think") → route ALL agents
- Vague/incomplete prompts ("I'm thinking of a project...", "so I had an idea...") → PM only
- Technical architecture, code, stack questions → Engineer only
- UI, design, UX, accessibility questions → Designer only
- Testing, security, bugs, vulnerabilities → QA/Security only
- Business, ROI, stakeholders, roadmap → PM only
- Broad project overview with multiple dimensions → 2-3 most relevant agents
- When genuinely unsure, pick the single most relevant agent rather than returning []

Return a JSON array only — no markdown, no explanation:
[{"agent_id": "<id>", "reason": "<one sentence why this agent fits>"}]
"""


def route(prompt: str, agents: list[AgentConfig]) -> list[dict]:
    """
    Route a user prompt to the relevant agents.
    Returns list of {"agent_id": str, "reason": str}.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY not set")

    from anthropic import Anthropic
    client = Anthropic(api_key=api_key)

    agent_descriptions = "\n".join(
        f'- id: "{a.agent_id}", name: "{a.name}", persona: "{a.persona[:120]}..."'
        for a in agents
    )

    user_message = f"Agents:\n{agent_descriptions}\n\nUser prompt: {prompt}"
    log.info(f"Router user message:\n{user_message}")

    resp = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=256,
        system=ROUTER_SYSTEM,
        messages=[{"role": "user", "content": user_message}],
    )

    raw = resp.content[0].text.strip()
    log.info(f"Router raw: {raw}")

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        result = json.loads(match.group()) if match else []

    log.info(f"Router → {[r['agent_id'] for r in result]}")
    return result
