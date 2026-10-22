"""Rank candidate resources. The LLM can only choose among them, never add verified ones."""

from typing import Any, Literal

from logos_engine import OpenAIClient
from pydantic import Field

from logos_experiment_design.agents.resources.models import Resource
from logos_experiment_design.agents.resources.survey import hub_repo_id, resource_id
from logos_experiment_design.agents.structured import structured_call
from logos_experiment_design.config import RunConfig
from logos_experiment_design.contracts import Record
from logos_experiment_design.packs import Pack
from logos_experiment_design.persistence.store import RunStore


class Choice(Record):
    resource_id: str
    rank: int = Field(ge=1)
    rationale: str = ""
    hypothesis_ids: list[str] = Field(default_factory=list)
    contamination_risk: Literal["low", "medium", "high", "unknown"] = "unknown"
    #: A metric: the PyPI package that implements it; acquire checks it.
    package: str | None = None


class Addition(Record):
    name: str
    kind: Literal["dataset", "benchmark", "baseline", "metric"]
    #: A Hub id lets acquire verify the addition; without one it stays unknown.
    hf_repo_id: str | None = None
    #: A metric: the PyPI package that implements it; acquire checks it.
    package: str | None = None


class Selection(Record):
    choices: list[Choice]
    additions: list[Addition] = Field(default_factory=list)


def select(
    store: RunStore,
    llm: OpenAIClient,
    cfg: RunConfig,
    pack: Pack,
    candidates: list[Resource],
    brief_md: str,
    comments: str = "",
    hypothesis_md: str = "",
    *,
    ctx: Any = None,
) -> list[Resource]:
    selection = structured_call(
        store,
        llm,
        cfg,
        "selector",
        {
            "brief": brief_md,
            "hypotheses": hypothesis_md,
            "comments": comments,
            "minimums": {"benchmark": pack.min_benchmarks, "baseline": pack.min_baselines},
            "candidates": [
                {
                    "resource_id": c.resource_id,
                    "kind": c.kind,
                    "name": c.name,
                    "origin": c.origin,
                    "source_url": c.source_url,
                }
                for c in candidates
            ],
        },
        Selection,
        ctx=ctx,
    )
    by_id = {c.resource_id: c for c in candidates}
    chosen: dict[str, Resource] = {}
    for choice in sorted(selection.choices, key=lambda c: c.rank):
        found = by_id.get(choice.resource_id)
        if found is None:
            store.event("benchmark.unknown_resource", {"resource_id": choice.resource_id})
            continue
        chosen.setdefault(
            found.resource_id,
            found.model_copy(
                update={
                    "rank": choice.rank,
                    "rationale": choice.rationale,
                    "hypothesis_ids": choice.hypothesis_ids,
                    "contamination_risk": choice.contamination_risk,
                    "package": found.package
                    or (choice.package if found.kind == "metric" else None),
                }
            ),
        )
    for candidate in candidates:  # a researcher's own dataset is never dropped
        if candidate.origin == "researcher":
            chosen.setdefault(candidate.resource_id, candidate)
    if comments.strip():
        for addition in selection.additions:
            rid = resource_id(addition.kind, addition.name)
            if rid not in by_id and rid not in chosen and addition.name.strip():
                hub_id = hub_repo_id(addition.hf_repo_id)
                chosen[rid] = Resource(
                    resource_id=rid,
                    kind=addition.kind,
                    name=addition.name,
                    origin="hf_hub" if hub_id else "researcher",
                    hf_repo_id=hub_id,
                    package=addition.package if addition.kind == "metric" else None,
                    status="unknown",
                    reasons=["requested by the researcher; not yet verified"],
                )
    return list(chosen.values())
