"""A valid batch of appraisals is stored before the next batch starts, so a stage cap that ends the
call in the middle leaves the appraisals already made in the workspace."""

import json
from types import SimpleNamespace
from typing import Any

import pytest
from logos_engine import StageCapReached
from logos_engine.agent import Reply, ToolCall, Usage
from logos_engine.harness import Actor, Workspace, bound_workspace
from logos_engine.testing.probe import ProbeCtx

from logos_hypothesis.evidence.appraisal import AppraiseArgs, _appraise, check_appraisal
from logos_hypothesis.evidence.models import (
    Card,
    Concept,
    Effect,
    Peco,
    Protocol,
)
from logos_hypothesis.names import ENGINE_KEY
from logos_hypothesis.settings import HypothesisSettings

_READING = {k: v for k, v in vars(HypothesisSettings()).items() if k.startswith("reading_")}

PROTOCOL = Protocol(
    version=1,
    question="Does remote work relate to satisfaction?",
    peco=Peco(population="developers", exposure="remote", comparator="office", outcome="sat"),
    exposures=[Concept(key="remote", label="Remote work", columns=["RemoteWork"])],
    outcomes=[Concept(key="satisfaction", label="Satisfaction", columns=["JobSat"])],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["remote work satisfaction"],
    locked=True,
)


_EFFECT = Effect(
    exposure="remote",
    outcome="satisfaction",
    measure="beta",
    value=0.2,
    direction="positive",
    quote="remote work raised satisfaction (beta 0.2)",
)


class _Host:
    def write(self, name: str, value: Any) -> None:
        pass


def _answer(ids: list[str]) -> Reply:
    appraisals = [
        {
            "card_id": i,
            "design": "cohort",
            "risk_of_bias": "low",
            "population_match": True,
            "reason": "a cohort of developers",
        }
        for i in ids
    ]
    call = ToolCall("a", "finish", json.dumps({"appraisals": appraisals}))
    # the first batch spends the whole stage budget: the second cannot start
    return Reply(tool_calls=(call,), usage=Usage(1_000, 0))


async def test_the_appraisals_of_a_finished_batch_stay_when_the_stage_cap_ends_the_call():
    ids = [f"card-r{n}" for n in range(1, 5)]
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ws.put("protocol", PROTOCOL.model_dump(mode="json"), Actor.code)
    ws.put(
        "cards",
        [Card(card_id=i, record_id=i[5:], effects=[_EFFECT]).model_dump(mode="json") for i in ids],
        Actor.code,
    )
    ctx = ProbeCtx(ENGINE_KEY, [_answer(ids[:2])], budget=1_000)
    ctx.settings = SimpleNamespace(
        screening_batch=2, screening_concurrency=1, **_READING, **vars(ctx.settings)
    )  # type: ignore[assignment]
    with bound_workspace(ws), pytest.raises(StageCapReached):
        await _appraise(ctx, AppraiseArgs())
    stored = [a["card_id"] for a in ws.get("appraisals") or []]
    assert stored == ids[:2]

    # side by side, both batches start with room, so both finish and stay; the spend past the
    # budget is stated in what the call returns, never left silent
    ctx = ProbeCtx(ENGINE_KEY, [_answer(ids[:2]), _answer(ids[2:])], budget=1_000)
    ctx.settings = SimpleNamespace(
        screening_batch=2, screening_concurrency=2, **_READING, **vars(ctx.settings)
    )  # type: ignore[assignment]
    ws.put("appraisals", [], Actor.agent)
    with bound_workspace(ws):
        got = await _appraise(ctx, AppraiseArgs())
    assert [a["card_id"] for a in ws.get("appraisals") or []] == ids
    assert got["pending"] == 0 and got["over_budget_tokens"] == 1_000


async def test_only_the_cards_that_carry_an_effect_are_appraised_and_the_check_is_met():
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ws.put("protocol", PROTOCOL.model_dump(mode="json"), Actor.code)
    cards = [
        Card(card_id="card-r1", record_id="r1", effects=[_EFFECT]),
        Card(card_id="card-r2", record_id="r2"),  # a mechanism card with no effect
    ]
    ws.put("cards", [c.model_dump(mode="json") for c in cards], Actor.code)
    ctx = ProbeCtx(ENGINE_KEY, [_answer(["card-r1"])], budget=100_000)
    ctx.settings = SimpleNamespace(
        screening_batch=2, screening_concurrency=1, **_READING, **vars(ctx.settings)
    )  # type: ignore[assignment]
    with bound_workspace(ws):
        got = await _appraise(ctx, AppraiseArgs())
        met = check_appraisal(ws)
    assert got["appraised"] == ["card-r1"] and got["pending"] == 0
    assert [a["card_id"] for a in ws.get("appraisals")] == ["card-r1"]
    assert met.ok and ctx.llm.sent and len(ctx.llm.sent) == 1
