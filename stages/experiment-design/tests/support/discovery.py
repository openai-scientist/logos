"""Doubles for the data suggestions: a fake repository and a model that screens its hits."""

import json
from typing import Any

import httpx
from logos_contract.artifacts import CandidateColumn, CandidateFile
from logos_discovery.sources import Hit
from logos_engine import (
    MemoryLogStore,
    Reply,
    StandaloneHost,
    TokenBudget,
    ToolCall,
    Usage,
    UsageMeter,
)


def hit(title: str, columns: tuple[str, ...] = (), **overrides: Any) -> Hit:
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
        "files": (
            CandidateFile(
                url=f"https://files.example.org/{slug}.csv",
                filename=f"{slug}.csv",
                format="csv",
                size_bytes=1000,
            ),
        ),
        "n_rows": 500,
        "n_columns": None,
        "columns": tuple(CandidateColumn(name=name, type="numeric") for name in columns),
    }
    return Hit(**{**values, **overrides})


class FakeSource:
    """A repository that answers every query with ``hits`` and keeps the queries it got."""

    key = "fake"

    def __init__(self, *hits: Hit):
        self.hits = list(hits)
        self.queries: list[str] = []

    def search(self, client: httpx.Client, query: str, limit: int) -> list[Hit]:
        self.queries.append(query)
        return self.hits[:limit]

    def enrich(self, client: httpx.Client, found: Hit) -> Hit:
        return found


class ScriptedModel:
    """Answers the brief with the fixed concepts of the task, and the screen with ``columns``:
    for each concept, the column it names when the hit lists it."""

    def __init__(self, columns: dict[str, str] | None = None):
        self.columns = columns or {}
        self.concepts: list[list[str]] = []  # the fixed concepts of each brief call

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        task = json.loads(next(m["content"] for m in messages if m["role"] == "user"))
        if messages[0]["content"].startswith("You prepare"):
            self.concepts.append(task["concepts"])
            body: dict[str, Any] = {
                "concepts": [{"name": n, "synonyms": [f"{n} alt"]} for n in task["concepts"]],
                "queries": ["survey data"],
            }
        else:
            names = [c["name"] for c in task["brief"]["concepts"]]
            body = {
                "hits": [
                    {
                        "id": item["id"],
                        "concept_columns": {
                            n: (
                                self.columns[n]
                                if self.columns.get(n) in [c["name"] for c in item["columns"]]
                                else None
                            )
                            for n in names
                        },
                        "fit": "strong",
                        "why": "It fits.",
                        "limits": "",
                    }
                    for item in task["hits"]
                ]
            }
        return Reply(
            tool_calls=(ToolCall("call-1", "submit", json.dumps(body)),), usage=Usage(10, 5)
        )


def make_host(model: ScriptedModel) -> StandaloneHost:
    budget = TokenBudget(10**9, name="stage")
    return StandaloneHost(
        model,
        budget=budget,
        usage=UsageMeter(budget=budget),
        engine_key="experiment_design",
        logs=MemoryLogStore(),
    )
