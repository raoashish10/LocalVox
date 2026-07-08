"""
General-purpose tools the LangGraph agent can call mid-turn.

web_search       — Exa (if EXA_API_KEY is set) with a DuckDuckGo fallback
get_current_datetime — wall-clock date / time / timezone
calculator       — safe arithmetic expression evaluator

All tools are real network calls (web_search) or
pure-Python (datetime, calculator) — no mocks or fixtures.
Tool latency is tracked by the call_tools node in agent.py.
"""

from __future__ import annotations

import ast
import json
import logging
import operator
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

from langchain_core.tools import tool

log = logging.getLogger(__name__)

_HTTP_TIMEOUT = 8  # seconds


def _http_get(url: str, headers: dict | None = None) -> str:
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _http_post(url: str, data: dict, headers: dict | None = None) -> str:
    body = json.dumps(data).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={**(headers or {}), "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:
        return resp.read().decode("utf-8", errors="replace")


# ── web search ────────────────────────────────────────────────────────────────

@tool
def web_search(query: str) -> str:
    """Search the web for current information. Returns the top 3 result
    titles and snippets. Use for news, facts, recent events, or anything
    that benefits from a live web lookup."""
    t0 = time.perf_counter()

    exa_key = os.environ.get("EXA_API_KEY", "")
    if exa_key:
        try:
            raw = _http_post(
                "https://api.exa.ai/search",
                {"query": query, "numResults": 3, "contents": {"text": {"maxCharacters": 500}}},
                headers={"x-api-key": exa_key},
            )
            results = json.loads(raw).get("results", [])
            elapsed_ms = (time.perf_counter() - t0) * 1000
            log.info(f"[tool] web_search (exa) ({query!r}) -> {len(results)} results ({elapsed_ms:.0f}ms)")
            return json.dumps({
                "results": [
                    {"title": r.get("title", ""), "snippet": (r.get("text") or "").strip(), "url": r.get("url", "")}
                    for r in results
                ] or [],
                **({"note": "No results found."} if not results else {}),
            })
        except Exception as e:
            log.warning(f"[tool] web_search exa failed, falling back to DuckDuckGo: {e}")

    try:
        # Try the ddgs package first (cleaner results). Note: PyPI's
        # "duckduckgo-search" was renamed to "ddgs" — the old package is a
        # deprecated shim that silently ignores the requested backend and
        # only ever scrapes Bing, which is flaky and often returns nothing.
        from ddgs import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        elapsed_ms = (time.perf_counter() - t0) * 1000
        log.info(f"[tool] web_search({query!r}) -> {len(results)} results ({elapsed_ms:.0f}ms)")
        if not results:
            return json.dumps({"results": [], "note": "No results found."})
        return json.dumps({
            "results": [
                {"title": r.get("title", ""), "snippet": r.get("body", ""), "url": r.get("href", "")}
                for r in results
            ]
        })
    except ImportError:
        pass

    # Fallback: DuckDuckGo HTML lite (no JS, scrape-safe)
    encoded = urllib.parse.quote_plus(query)
    url = f"https://lite.duckduckgo.com/lite/?q={encoded}"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; LocalVox/1.0)"}
    try:
        html = _http_get(url, headers)
        # Pull out <a class="result-link"> text and <td class="result-snippet"> text
        import re
        titles = re.findall(r'class="result-link"[^>]*>(.*?)</a>', html, re.DOTALL)
        snippets = re.findall(r'class="result-snippet"[^>]*>(.*?)</td>', html, re.DOTALL)
        clean = lambda s: re.sub(r'<[^>]+>', '', s).strip()
        results = [
            {"title": clean(t), "snippet": clean(s)}
            for t, s in zip(titles[:3], snippets[:3])
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000
        log.info(f"[tool] web_search (fallback) ({query!r}) -> {len(results)} results ({elapsed_ms:.0f}ms)")
        return json.dumps({"results": results})
    except Exception as e:
        log.warning(f"[tool] web_search fallback failed: {e}")
        return json.dumps({"error": str(e)})


# ── datetime ──────────────────────────────────────────────────────────────────

@tool
def get_current_datetime(timezone_name: str = "local") -> str:
    """Return the current date, time, day of week, and timezone. Optionally
    pass a timezone_name like 'UTC', 'US/Eastern', 'Europe/London'. Defaults
    to the system local time."""
    t0 = time.perf_counter()
    try:
        if timezone_name in ("local", "", "system"):
            now = datetime.now()
            tz_label = datetime.now(timezone.utc).astimezone().tzname() or "local"
        else:
            import zoneinfo
            tz = zoneinfo.ZoneInfo(timezone_name)
            now = datetime.now(tz=tz)
            tz_label = timezone_name
    except Exception:
        now = datetime.now()
        tz_label = "local"

    result = {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "day_of_week": now.strftime("%A"),
        "timezone": tz_label,
        "iso8601": now.isoformat(),
    }
    elapsed_ms = (time.perf_counter() - t0) * 1000
    log.info(f"[tool] get_current_datetime -> {result['date']} {result['time']} ({elapsed_ms:.0f}ms)")
    return json.dumps(result)


# ── calculator ────────────────────────────────────────────────────────────────

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression and return the result.
    Supports +, -, *, /, **, %, // and parentheses. Examples:
    '2 + 2', '(15 * 4) / 3', '2 ** 10', '355 / 113'."""
    t0 = time.perf_counter()
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval(tree)
        # Round floats that are very close to integers for cleaner speech
        if isinstance(result, float) and result == int(result):
            result = int(result)
        elif isinstance(result, float):
            result = round(result, 10)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        log.info(f"[tool] calculator({expression!r}) -> {result} ({elapsed_ms:.0f}ms)")
        return json.dumps({"expression": expression, "result": result})
    except ZeroDivisionError:
        return json.dumps({"error": "division_by_zero", "expression": expression})
    except Exception as e:
        log.warning(f"[tool] calculator({expression!r}) failed: {e}")
        return json.dumps({"error": str(e), "expression": expression})


# ── registry ──────────────────────────────────────────────────────────────────

TOOLS = [web_search, get_current_datetime, calculator]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def _to_anthropic_schema(t) -> dict:
    schema = t.args_schema.model_json_schema()
    schema.pop("title", None)
    return {"name": t.name, "description": t.description, "input_schema": schema}


ANTHROPIC_TOOL_SCHEMAS = [_to_anthropic_schema(t) for t in TOOLS]
