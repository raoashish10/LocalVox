"""
Shared session memory — all agents read from and write to a common context.

After each agent responds, Claude extracts key facts from the exchange.
Before each agent responds, the accumulated facts are injected into their
system prompt so agents build on each other rather than starting fresh.
"""

from __future__ import annotations
import logging
import os

log = logging.getLogger(__name__)

CLAUDE_MODEL = "claude-haiku-4-5-20251001"

EXTRACT_SYSTEM = """
You are a memory extractor for a multi-agent assistant session.

Given an agent's name, the user's prompt, and the agent's response, extract 0-3 concise facts worth remembering for future turns. Focus on:
- Project details the user revealed (domain, stack, goals, constraints)
- Decisions or conclusions reached
- Open questions or concerns raised
- Context that would help other agents avoid repeating or contradicting

Return a JSON array of short strings only. No markdown. Examples:
["User is building a SaaS tool for dental clinics", "MVP deadline is 6 weeks", "Auth strategy not yet decided"]

If nothing new is worth remembering, return: []
"""


class SharedMemory:
    def __init__(self):
        self.facts: list[str] = []

    def context_block(self) -> str:
        if not self.facts:
            return ""
        lines = "\n".join(f"- {f}" for f in self.facts)
        return (
            f"\n\n[Background — facts already established in earlier turns of this conversation]\n"
            f"{lines}\n"
            f"[End background — this is context you already know. Do not repeat these facts, "
            f"thank the user for sharing them, or treat them as something the user just said "
            f"to you — build on them]"
        )

    def add_facts(self, new_facts: list[str]):
        for f in new_facts:
            f = f.strip()
            if f and f not in self.facts:
                self.facts.append(f)
                log.info(f"Memory: + {f}")

    def extract_and_store(self, agent_name: str, prompt: str, response: str):
        """Synchronously extract facts from an exchange and store them."""
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            return

        try:
            import json, re
            from anthropic import Anthropic
            client = Anthropic(api_key=api_key)

            user_msg = (
                f"Agent: {agent_name}\n"
                f"User said: {prompt}\n"
                f"Agent responded: {response}"
            )
            resp = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=128,
                system=EXTRACT_SYSTEM,
                messages=[{"role": "user", "content": user_msg}],
            )
            raw = resp.content[0].text.strip()
            try:
                facts = json.loads(raw)
            except json.JSONDecodeError:
                match = re.search(r"\[.*\]", raw, re.DOTALL)
                facts = json.loads(match.group()) if match else []

            self.add_facts(facts)
        except Exception as e:
            log.warning(f"Memory extraction failed: {e}")
