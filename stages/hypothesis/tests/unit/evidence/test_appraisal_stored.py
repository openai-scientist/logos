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

from logos_hypothesis.evidence.appraisal import AppraiseArgs, _appraise
from logos_hypothesis.evidence.models import (
    REVIEW_LIMIT,
    Card,
    Concept,
    Peco,
    Protocol,
    Screening,
    ScreeningDecision,
)
from logos_hypothesis.evidence.review_round import ReviewRoundArgs, _review_round
from logos_hypothesis.names import ENGINE_KEY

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
        [Card(card_id=i, record_id=i[5:]).model_dump(mode="json") for i in ids],
        Actor.code,
    )
    ctx = ProbeCtx(ENGINE_KEY, [_answer(ids[:2])], budget=1_000)
    ctx.settings = SimpleNamespace(screening_batch=2, **vars(ctx.settings))  # type: ignore[assignment]
    with bound_workspace(ws), pytest.raises(StageCapReached):
        await _appraise(ctx, AppraiseArgs())
    stored = [a["card_id"] for a in ws.get("appraisals") or []]
    assert stored == ids[:2]


async def test_a_round_with_no_room_makes_no_call_and_records_what_it_left():
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ws.put("protocol", PROTOCOL.model_dump(mode="json"), Actor.code)
    ws.put("search_log", [{"query": "q"}], Actor.code)
    ws.put("records", [], Actor.code)
    # one card is read already, so the first part may not pass the reserve
    ws.put("cards", [Card(card_id="card-r0", record_id="r0").model_dump(mode="json")], Actor.code)
    ws.put(
        "screening",
        [
            Screening(
                record_id=r,
                decisions=[
                    ScreeningDecision(record_id=r, screener="first", include=True, score=0.9)
                ],
                include=True,
            ).model_dump(mode="json")
            for r in ("r0", "r1", "r2")
        ],
        Actor.code,
    )
    ctx = ProbeCtx(ENGINE_KEY, [_answer([])], budget=1_000)
    ctx.settings = SimpleNamespace(  # type: ignore[assignment]
        review_reserve_share=0.25, review_round_share=0.2, card_concurrency=2, **vars(ctx.settings)
    )
    ctx.budget.charge(800)  # 200 left, under the reserve of 250
    run = _review_round(lambda c: None, lambda w: None, lambda w: "")  # type: ignore[arg-type]
    with bound_workspace(ws):
        got = await run(ctx, ReviewRoundArgs(reason="the first round"))
    assert got["stopped"]["cards_pending"] == 2 and ctx.llm.sent == []
    assert ws.get(REVIEW_LIMIT)["cards_pending"] == 2
