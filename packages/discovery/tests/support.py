"""Doubles for the pipeline tests: a scripted model, fake sources and hand-built hits."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
from logos_contract.artifacts.discovery import CandidateColumn, CandidateFile
from logos_engine import (
    MemoryLogStore,
    Reply,
    StandaloneHost,
    TokenBudget,
    ToolCall,
    Usage,
    UsageMeter,
)

from logos_discovery.sources import Hit

BRIEF = {
    "concepts": [
        {"name": "income", "synonyms": ["earnings", "wages"], "variable_hints": ["INC"]},
        {"name": "health", "synonyms": ["wellbeing"], "variable_hints": []},
    ],
    "queries": ["income health"],
}

Screener = Callable[[dict[str, Any]], list[dict[str, Any]]]


def screen_all(fit: str = "strong") -> Screener:
    """Answer every hit with ``fit`` and the columns that are named like a concept."""

    def answer(task: dict[str, Any]) -> list[dict[str, Any]]:
        names = [c["name"] for c in task["brief"]["concepts"]]
        return [
            {
                "id": hit["id"],
                "concept_columns": {
                    n: (n if n in [c["name"] for c in hit["columns"]] else None) for n in names
                },
                "fit": fit,
                "why": "It fits.",
                "limits": "",
            }
            for hit in task["hits"]
        ]

    return answer


class ScriptedModel:
    """A model client that answers the brief call and the screen call from callables."""

    def __init__(self, screen: Screener | None = None, brief: dict[str, Any] | None = None):
        self.screen = screen or screen_all()
        self.brief = BRIEF if brief is None else brief
        self.tasks: list[dict[str, Any]] = []  # the task of each screen call

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        task = json.loads(next(m["content"] for m in messages if m["role"] == "user"))
        if messages[0]["content"].startswith("You prepare"):
            body = self.brief
        else:
            self.tasks.append(task)
            body = {"hits": self.screen(task)}
        return Reply(
            tool_calls=(ToolCall("call-1", "submit", json.dumps(body)),), usage=Usage(10, 5)
        )


def make_host(model: ScriptedModel) -> StandaloneHost:
    budget = TokenBudget(10**9, name="stage")
    return StandaloneHost(
        model,
        budget=budget,
        usage=UsageMeter(budget=budget),
        engine_key="dataset",
        logs=MemoryLogStore(),
    )


def file(name: str = "data.csv", size: int | None = 1000, fmt: str | None = None) -> CandidateFile:
    return CandidateFile(
        url=f"https://files.example.org/{name}",
        filename=name,
        format=fmt or name.rsplit(".", 1)[-1],
        size_bytes=size,
    )


def hit(title: str = "Income and health", **overrides: Any) -> Hit:
    slug = title.lower().replace(" ", "-")
    values: dict[str, Any] = {
        "source": "zenodo",
        "repository": "Zenodo",
        "record_id": slug,
        "doi": None,
        "title": title,
        "description": "A survey.",
        "source_url": f"https://zenodo.example.org/{slug}",
        "access": "open",
        "access_note": None,
        "license": "cc-by-4.0",
        "files": (file(),),
        "n_rows": 100,
        "n_columns": None,
        "columns": (),
    }
    return Hit(**{**values, **overrides})


def columns(*names: str) -> tuple[CandidateColumn, ...]:
    return tuple(CandidateColumn(name=n, type="numeric") for n in names)


@dataclass
class FakeSource:
    key: str
    hits: dict[str, list[Hit]] = field(default_factory=dict)  # by query; "*" answers any
    fails: bool = False
    enriched: dict[str, Hit] = field(default_factory=dict)  # by title
    queries: list[str] = field(default_factory=list)

    def search(self, client: httpx.Client, query: str, limit: int) -> list[Hit]:
        self.queries.append(query)
        if self.fails:
            raise httpx.ConnectError("down")
        return (self.hits.get(query) or self.hits.get("*") or [])[:limit]

    def enrich(self, client: httpx.Client, hit: Hit) -> Hit:
        return self.enriched.get(hit.title, hit)
