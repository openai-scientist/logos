"""Run the hypothesis stage's own screening on a task's pool.

The stage's ``screen`` tool (``evidence.screening.screening_tools``) is called the way the stage's
code calls it, with no record ids, on a workspace that holds a locked protocol and the pool as the
records of one search round. Only the host is the bench's: the stage's settings with
``review_depth``, a round cap equal to the pool so code leaves no record out, and a token budget
the screening cannot exhaust. The DOI lookup of records with no abstract answers nothing: such a
record is read on its title alone and never included, as in a run where no source has its
abstract.

The protocol is built from the dataset: the question is the review's title and the one inclusion
criterion is the review's own abstract. SYNERGY gives no eligibility criteria and no PECO.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from logos_contract import ModelConfig, ModelRole
from logos_engine import StandaloneHost, TokenBudget, UsageMeter
from logos_engine.agent import Reply, ToolCall, Usage
from logos_engine.harness import Actor, Workspace, bound_workspace
from logos_hypothesis.evidence.models import Protocol, Screening
from logos_hypothesis.evidence.screening import REASONS, ScreenArgs, screening_tools
from logos_hypothesis.literature.models import SearchReport
from logos_hypothesis.llm.factory import client_factory
from logos_hypothesis.names import ENGINE_KEY
from logos_hypothesis.settings import HypothesisSettings

from logos_eval.env import ModelEnv
from logos_eval.review_bench.synergy import Task

#: A budget no screening of a bench pool reaches, so ``search_budget_share`` stops nothing.
UNLIMITED = 10**12
#: Calls of ``screen`` for one pool: the first, and again for what a failed batch left.
TRIES = 3
_NOT_GIVEN = "Not stated separately by the dataset; read the inclusion criterion."


def protocol_for(review: dict[str, Any]) -> Protocol:
    criterion = (
        "Studies that this systematic review includes, as the review's own abstract states its "
        f"aim and scope: {review['abstract']}"
        if review["abstract"]
        else f"Studies that the systematic review titled '{review['title']}' includes."
    )
    concept = {"key": "topic", "label": review["title"]}
    return Protocol(
        version=1,
        question=review["title"],
        peco={
            "population": _NOT_GIVEN,
            "exposure": _NOT_GIVEN,
            "comparator": _NOT_GIVEN,
            "outcome": _NOT_GIVEN,
        },
        exposures=[concept],
        outcomes=[concept],
        inclusion=[criterion],
        exclusion=["Studies that do not meet the inclusion criterion."],
        sources=["openalex"],
        search_strings=[review["title"]],
        locked=True,
    )


class _NoLookup:
    async def lookup(self, dois: list[str]) -> SearchReport:
        return SearchReport()


class _Host(StandaloneHost):
    def __init__(self, clients: dict[str, Any], settings: HypothesisSettings, run_id: str):
        budget = TokenBudget(UNLIMITED, name="stage")
        super().__init__(
            clients.get("stage"),
            budget=budget,
            usage=UsageMeter(budget=budget),
            engine_key=ENGINE_KEY,
        )
        self.clients = clients
        self.settings = settings
        self.run_id = run_id

    def llm_tools(self, role: str) -> Any:
        return self.clients[str(role)]

    def write(self, name: str, value: Any) -> None:
        return None


Clients = Callable[[UsageMeter, HypothesisSettings], dict[str, Any]]


def model_clients(stage: ModelEnv, review: ModelEnv) -> Clients:
    """The stage's own clients, built by its factory from the run's two models."""
    build = client_factory()

    def make(usage: UsageMeter, settings: HypothesisSettings) -> dict[str, Any]:
        return {
            role.value: build(role, ModelConfig.model_validate(env.as_request()), usage, settings)
            for role, env in ((ModelRole.stage, stage), (ModelRole.review, review))
        }

    return make


class StandIn:
    """A screener that answers every record the same way, with no model: the scorer's controls."""

    reply_cap = 1

    def __init__(self, include: bool):
        self.include = include

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        task = json.loads(next(m["content"] for m in messages if m["role"] == "user"))
        decisions = [
            {
                "record_id": item["record_id"],
                "include": self.include,
                "score": 1.0,
                "reason": None if self.include else REASONS[0],
            }
            for item in task["records"]
        ]
        call = ToolCall(id="stand-in", name="finish", arguments={"decisions": decisions})
        return Reply(tool_calls=(call,), usage=Usage(0, 0))


def stand_in_clients(include: bool) -> Clients:
    def make(usage: UsageMeter, settings: HypothesisSettings) -> dict[str, Any]:
        return {"stage": StandIn(include), "review": StandIn(include)}

    return make


async def screen_pool(task: Task, depth: str, clients: Clients, run_id: str) -> dict[str, Any]:
    """The stage's screening of ``task``'s pool: its final decision per record, the records it
    did not screen, its tokens by role and the seconds it took."""
    settings = HypothesisSettings(
        review_depth=depth, max_screened_per_round=max(len(task.records), 1)
    )
    host = _Host({}, settings, run_id)
    host.clients = clients(host.usage, settings)
    ws = Workspace(host)
    ws.put("protocol", protocol_for(task.review).model_dump(mode="json"), Actor.code)
    ws.put("records", task.records, Actor.code)
    ws.put("search_ranks", {}, Actor.code)
    tool = screening_tools(lambda ctx: _NoLookup())[0].tool
    answers: list[dict[str, Any]] = []
    started = time.monotonic()
    with bound_workspace(ws):
        for _ in range(TRIES):
            answer = await tool.run(host, ScreenArgs())
            answers.append(answer)
            if not answer.get("left"):
                break
    seconds = time.monotonic() - started
    screenings = [Screening.model_validate(s) for s in ws.get("screening") or []]
    screened = {s.record_id for s in screenings}
    return {
        "decisions": {s.record_id: s.include for s in screenings},
        "title_only": sorted(s.record_id for s in screenings if s.title_only),
        "third_screener": sum(1 for s in screenings if len(s.decisions) == 3),
        "kappa": ws.get("kappa"),
        "not_screened": [r["record_id"] for r in task.records if r["record_id"] not in screened],
        "answers": answers,
        "usage": host.usage.snapshot(),
        "seconds": seconds,
    }
