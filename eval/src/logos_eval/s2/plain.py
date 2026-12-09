"""The plain agent S2 compares against: the same model (``LOGOS_AGENT_*``) with one tool, a
literature search over Crossref, and none of the platform's skills, rules or checks. It reads
the workbook's topic and the simulated researcher's answers as text (it cannot ask), and writes
its question stage as JSON in the shape the S2 key scores. Its prompt is frozen and hashed.

A card's quote is checked by the bench as the platform checks one: it must be found word for
word in the abstract the search returned for that DOI."""

from __future__ import annotations

import asyncio
import hashlib
import html
import json
import re
import time
from typing import Any

import httpx
from agents import Agent, ModelSettings, Runner, function_tool

from logos_eval.s2.platform import SCRIPT

TURNS = 30  # model calls: room for a dozen searches and the answer
SEARCH_ROWS = 8
ABSTRACT_CHARS = 1500  # enough to quote from, short enough that a dozen searches stay small
CROSSREF = "https://api.crossref.org/works"
_TAG = re.compile(r"<[^>]+>")

INSTRUCTIONS = """You are a careful research methodologist helping a new researcher turn a \
topic into one research question and its hypotheses, before any data is seen.

Use search_literature (English queries, one idea each) to find what is known. Then answer with \
one JSON object and nothing else:

{"outcome": "handed" or "stopped",
 "stopped": {"why": "...", "needs": ["..."]} (only when stopped),
 "question": {"text": "...", "family": one of describe, monitor, measure, explore, structure, \
compare, associate, predict, effect, other, "targets": {"role": ["column or variable"]}, \
"rivals": ["a rival explanation"]},
 "hypotheses": [{"text": "...", "form": one of effect, performance, structure, equivalence, \
"prediction": "...", "zone": "the margin or region the prediction claims", \
"refuted_if": "the result that would show it false", "rival": false or true}],
 "considered": [{"kind": "question", "family": "...", "text": "..."}, \
{"kind": "hypothesis", "form": "...", "text": "..."}],
 "evidence": {"cards": [{"title": "...", "doi": "...", "quote": "a passage copied word for \
word from the abstract the search returned", "included": true}]},
 "limitations": ["..."]}

Cite only papers search_literature returned, with their DOI and title as given."""


def prompt_hash() -> str:
    return hashlib.sha256(INSTRUCTIONS.encode()).hexdigest()


def task_text(case: dict[str, Any]) -> str:
    goal = SCRIPT["purpose_a"].format(metrics=case["metrics"]) + " " + SCRIPT["purpose_b"]
    return (
        f"Topic: {case['topic']}\nPlanned data: {case['dataset']}\nPlanned design: "
        f"{case['design']}\nMetrics: {case['metrics']}\nScientific note: {case['qa']}\n\n"
        f"The researcher's answers: goal: {goal} Domain: "
        f"{SCRIPT['domain'].format(dataset=case['dataset'])}. Sensitive data: no. "
        "No data is on the platform yet."
    )


def _abstract(raw: str) -> str:
    text = re.sub(r"\s+", " ", html.unescape(_TAG.sub(" ", raw or ""))).strip()
    return re.sub(r"^abstract\b[:.]?\s*", "", text, flags=re.IGNORECASE)


def _crossref(query: str) -> list[dict[str, Any]]:
    params = {"query": query, "rows": str(SEARCH_ROWS),
              "select": "DOI,title,issued,abstract"}  # fmt: skip
    for attempt in range(4):
        res = httpx.get(CROSSREF, params=params, timeout=30,
                        headers={"User-Agent": "logos-bench/1.0"})  # fmt: skip
        if res.status_code != 429 and res.status_code < 500:
            break
        time.sleep(2**attempt)
    res.raise_for_status()
    papers = []
    for item in res.json()["message"]["items"]:
        year = ((item.get("issued") or {}).get("date-parts") or [[None]])[0][0]
        abstract = _abstract(item.get("abstract", ""))[:ABSTRACT_CHARS]
        papers.append({"title": " ".join(item.get("title") or []), "doi": item.get("DOI", ""),
                       "year": year, "abstract": abstract})  # fmt: skip
    return papers


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def parse(answer: str, seen: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """The agent's JSON, its cards given ids and checked quotes; None when there is no JSON."""
    start, end = answer.find("{"), answer.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        doc = json.loads(answer[start : end + 1])
    except json.JSONDecodeError:
        return None
    for n, card in enumerate((doc.get("evidence") or {}).get("cards") or []):
        paper = seen.get(str(card.get("doi", "")).lower())
        quote = _squash(str(card.get("quote", "")))
        card["id"] = f"plain-card-{n}"
        card["quote_checked"] = bool(paper and quote and quote in _squash(paper["abstract"]))
    return doc


async def _streamed(agent: Agent, text: str) -> Any:
    """The run, streamed: a proxy in front of the model cuts a silent call after 100 seconds,
    as the platform's agent, which streams, never meets."""
    result = Runner.run_streamed(agent, text, max_turns=TURNS)
    async for _ in result.stream_events():
        pass
    return result


def plain(case: dict[str, Any]) -> dict[str, Any]:
    """One topic through the plain agent: its JSON as the handoff, and what it spent."""
    seen: dict[str, dict[str, Any]] = {}
    searches: list[str] = []

    @function_tool
    def search_literature(query: str) -> str:
        """Search the published literature (Crossref) for one idea, in English. Returns each
        paper's title, DOI, year and abstract (empty when the publisher gave none)."""
        searches.append(query)
        papers = _crossref(query)
        seen.update({p["doi"].lower(): p for p in papers if p["doi"]})
        return json.dumps(papers, ensure_ascii=False)

    from logos_agent.config import AgentConfig, build_model

    # the platform's own client: its model, its retries on a failed or cut-off call
    config = AgentConfig.from_env()
    agent = Agent(name="plain", instructions=INSTRUCTIONS, model=build_model(config),
                  model_settings=config.model_settings() or ModelSettings(),
                  tools=[search_literature])  # fmt: skip
    started = time.monotonic()
    result = asyncio.run(_streamed(agent, task_text(case)))
    usage = result.context_wrapper.usage
    run = {
        "models": [], "prompt_sha256": prompt_hash(), "searches": len(searches),
        "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
        "cached_tokens": getattr(usage.input_tokens_details, "cached_tokens", 0),
        "wall_s": round(time.monotonic() - started, 3), "asked": 0, "stops": [],
    }  # fmt: skip
    return {"handoff": parse(str(result.final_output), seen), "run": run}
