"""
Mock tools the LangGraph agent can call mid-turn.

check_order_status / lookup_account hit a local fixture dict instead of a
real API — good enough for a demo, and it means the tool call path can be
exercised offline with deterministic latency.

Anthropic tool schemas are derived from these functions with
langchain_core's function-calling helper so we don't need the full
langchain_anthropic chat-model wrapper just to get JSON schemas.
"""

from __future__ import annotations

import json
import logging
import random
import time

from langchain_core.tools import tool

log = logging.getLogger(__name__)


def _to_anthropic_schema(t) -> dict:
    """Anthropic's tools=[...] shape: {name, description, input_schema}.
    Built from the @tool function's pydantic args_schema directly — avoids
    depending on langchain_anthropic just for schema conversion."""
    schema = t.args_schema.model_json_schema()
    schema.pop("title", None)
    return {"name": t.name, "description": t.description, "input_schema": schema}

# ── fixtures ──────────────────────────────────────────────────────────────

_ORDERS = {
    "A1001": {"status": "shipped",    "item": "Wireless Keyboard", "eta": "2026-07-07"},
    "A1002": {"status": "processing", "item": "USB-C Hub",         "eta": "2026-07-10"},
    "A1003": {"status": "delivered",  "item": "Monitor Stand",     "eta": "2026-07-01"},
    "A1004": {"status": "delayed",    "item": "Desk Lamp",         "eta": "2026-07-15"},
}

_ACCOUNTS = {
    "ACC-100": {"name": "Jordan Lee",   "plan": "Pro",   "status": "active"},
    "ACC-200": {"name": "Priya Nair",   "plan": "Team",  "status": "past_due"},
    "ACC-300": {"name": "Sam Okafor",   "plan": "Free",  "status": "active"},
}

# Simulated "network" round trip for the stub lookup. Real APIs would sit
# here instead; this keeps the tool call in-budget (<200ms) but non-instant
# so latency logging/measurement means something.
_SIM_LATENCY_RANGE_S = (0.03, 0.09)


@tool
def check_order_status(order_id: str) -> str:
    """Look up the shipping status of a customer order by its order ID
    (e.g. 'A1001'). Returns status, item, and estimated delivery date."""
    t0 = time.perf_counter()
    time.sleep(random.uniform(*_SIM_LATENCY_RANGE_S))
    order = _ORDERS.get(order_id.strip().upper())
    elapsed_ms = (time.perf_counter() - t0) * 1000

    if not order:
        log.info(f"[tool] check_order_status({order_id!r}) -> NOT FOUND  ({elapsed_ms:.0f}ms)")
        return json.dumps({"error": "not_found", "order_id": order_id})

    log.info(f"[tool] check_order_status({order_id!r}) -> {order}  ({elapsed_ms:.0f}ms)")
    return json.dumps(order)


@tool
def lookup_account(account_id: str) -> str:
    """Look up a customer account by its account ID (e.g. 'ACC-100').
    Returns the account holder's name, plan tier, and billing status."""
    t0 = time.perf_counter()
    time.sleep(random.uniform(*_SIM_LATENCY_RANGE_S))
    account = _ACCOUNTS.get(account_id.strip().upper())
    elapsed_ms = (time.perf_counter() - t0) * 1000

    if not account:
        log.info(f"[tool] lookup_account({account_id!r}) -> NOT FOUND  ({elapsed_ms:.0f}ms)")
        return json.dumps({"error": "not_found", "account_id": account_id})

    log.info(f"[tool] lookup_account({account_id!r}) -> {account}  ({elapsed_ms:.0f}ms)")
    return json.dumps(account)


TOOLS = [check_order_status, lookup_account]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
ANTHROPIC_TOOL_SCHEMAS = [_to_anthropic_schema(t) for t in TOOLS]
