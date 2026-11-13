"""Appraisal: batching, the id and design checks, coverage."""

import json
import threading
from typing import Any

from logos_engine import UsageMeter
from logos_engine.agent import Reply
from logos_engine.budget import TokenBudget
from logos_engine.harness import Actor, Workspace, bound_workspace
from logos_engine.host import claim
from logos_engine.testing import tool_reply

from logos_hypothesis.engine import build_spec
from logos_hypothesis.evidence.appraisal import (
    APPRAISE,
    APPRAISE_PROGRESS,
    appraisal_tools,
    check_appraisal,
)
from logos_hypothesis.evidence.models import Appraisal, Card, Concept, Peco, Protocol, Quoted
from logos_hypothesis.settings import HypothesisSettings

PROTOCOL = Protocol(
    version=1,
    question="Does remote work change satisfaction?",
    peco=Peco(population="developers", exposure="remote", comparator="office", outcome="mood"),
    exposures=[Concept(key="remote", label="Remote work")],
    outcomes=[Concept(key="satisfaction", label="Job satisfaction")],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["remote work"],
    locked=True,
)


def _appraisal(card_id: str, **kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "card_id": card_id,
        "design": "cohort",
        "risk_of_bias": "some_concerns",
        "population_match": True,
        "reason": "An abstract-level cohort.",
    }
    return {**base, **kw}


class _LLM:
    max_tokens = 1

    def __init__(self, replies: list[Reply]):
        self.replies = replies
        self.calls = 0
        self.sent: list[list[dict[str, Any]]] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        self.sent.append(json.loads(json.dumps(messages, default=str)))
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply


class _Ctx:
    """What ``run_call`` uses from a run context, with a scripted model."""

    engine_key = "hypothesis"

    def __init__(self, replies: list[Reply], batch: int = 10):
        self.llm = _LLM(replies)
        self.budget = TokenBudget(1_000_000, name="stage")
        self.usage = UsageMeter(budget=self.budget)
        self.settings = HypothesisSettings(screening_batch=batch)
        self.writes: dict[str, Any] = {}
        self.events: list[tuple[str, dict[str, Any]]] = []
        self._keys: dict[str, int] = {}
        self._lock = threading.Lock()

    @property
    def llm_calls(self) -> int:
        return self.llm.calls

    def llm_tools(self, role: str) -> _LLM:
        return self.llm

    def claim_key(self, key: str) -> str:
        return claim(self._keys, self._lock, key)

    def agent_logs(self) -> None:
        return None

    def checkpoint(self) -> None:
        return None

    def write(self, name: str, value: Any) -> None:
        self.writes[name] = value

    def emit(self, kind: str, payload: dict[str, Any], **_: Any) -> None:
        self.events.append((kind, payload))


def _workspace(ctx: _Ctx, n: int = 3) -> Workspace:
    ws = Workspace(ctx)
    ws.put("protocol", PROTOCOL.model_dump(mode="json"), Actor.code)
    cards = [Card(card_id=f"card-r{i}", record_id=f"r{i}") for i in range(1, n + 1)]
    ws.put("cards", [c.model_dump(mode="json") for c in cards], Actor.agent)
    return ws


def _answer(*ids: str, **kw: Any) -> Reply:
    return tool_reply(("finish", {"appraisals": [_appraisal(i, **kw) for i in ids]}))


async def _run_tool(ctx: _Ctx, ws: Workspace, **args: Any) -> dict[str, Any]:
    [harness_tool] = appraisal_tools()
    assert harness_tool.action == APPRAISE.name
    tool = harness_tool.tool
    with bound_workspace(ws):
        return await tool.run(ctx, tool.args(**args))


async def test_appraisal_calls_once_per_batch_and_stores_every_appraisal():
    ctx = _Ctx([_answer("card-r1", "card-r2"), _answer("card-r3")], batch=2)
    ws = _workspace(ctx)
    result = await _run_tool(ctx, ws)
    assert result == {"appraised": ["card-r1", "card-r2", "card-r3"], "failed": []}
    assert ctx.llm.calls == 2
    assert [a["card_id"] for a in ws.get("appraisals")] == ["card-r1", "card-r2", "card-r3"]
    assert all(a["label"] == "rapid appraisal" for a in ws.get("appraisals"))
    assert check_appraisal(ws).ok
    # each batch that ends tells the researcher how far the appraisal is
    progress = [p for kind, p in ctx.events if kind == APPRAISE_PROGRESS]
    assert [(p["done"], p["total"]) for p in progress] == [(2, 3), (3, 3)]
    assert APPRAISE_PROGRESS in build_spec().activity_types


async def test_appraisal_shows_the_protocol_population_to_the_model():
    ctx = _Ctx([_answer("card-r1")])
    await _run_tool(ctx, _workspace(ctx, n=1))
    assert "developers" in json.dumps(ctx.llm.sent[0])


async def test_the_population_is_the_one_of_the_first_protocol_version_not_a_widened_one():
    ctx = _Ctx([_answer("card-r1")])
    ws = _workspace(ctx, n=1)
    widened = PROTOCOL.model_copy(
        update={
            "version": 2,
            "peco": PROTOCOL.peco.model_copy(update={"population": "any employed adults"}),
        }
    )
    ws.put("protocol", widened.model_dump(mode="json"), Actor.agent)
    await _run_tool(ctx, ws)
    sent = json.dumps(ctx.llm.sent[0])
    assert "developers" in sent and "any employed adults" not in sent


async def test_an_answer_with_missing_or_extra_ids_is_repaired():
    ctx = _Ctx([_answer("card-r1", "card-r9"), _answer("card-r1", "card-r2")])
    ws = _workspace(ctx, n=2)
    result = await _run_tool(ctx, ws)
    assert result["appraised"] == ["card-r1", "card-r2"]
    assert ctx.llm.calls == 2
    repair = json.dumps(ctx.llm.sent[1])
    assert "no appraisal for" in repair and "card-r2" in repair
    assert "card-r9" in repair


async def test_an_answer_with_a_repeated_id_is_repaired():
    ctx = _Ctx([_answer("card-r1", "card-r1"), _answer("card-r1")])
    ws = _workspace(ctx, n=1)
    await _run_tool(ctx, ws)
    assert "more than one appraisal" in json.dumps(ctx.llm.sent[1])
    assert len(ws.get("appraisals")) == 1


async def test_an_answer_with_an_unknown_design_is_repaired():
    ctx = _Ctx([_answer("card-r1", design="meta_analysis"), _answer("card-r1")])
    ws = _workspace(ctx, n=1)
    result = await _run_tool(ctx, ws)
    assert result["appraised"] == ["card-r1"]
    assert ctx.llm.calls == 2
    assert ws.get("appraisals")[0]["design"] == "cohort"


async def test_appraisal_with_no_ids_skips_cards_already_appraised():
    ctx = _Ctx([_answer("card-r2")])
    ws = _workspace(ctx, n=2)
    ws.put("appraisals", [Appraisal(**_appraisal("card-r1")).model_dump(mode="json")], Actor.agent)
    result = await _run_tool(ctx, ws)
    assert result["appraised"] == ["card-r2"]
    assert ctx.llm.calls == 1


def test_code_appraises_only_while_a_card_has_no_appraisal():
    from logos_hypothesis.evidence.appraisal import appraise_call

    ctx = _Ctx([])
    ws = _workspace(ctx, n=2)
    name, args = appraise_call(ws)
    assert name == "appraise" and args.card_ids == []
    ws.put("appraisals", [Appraisal(**_appraisal("card-r1")).model_dump(mode="json")], Actor.agent)
    assert appraise_call(ws) is not None
    both = [Appraisal(**_appraisal(f"card-r{i}")).model_dump(mode="json") for i in (1, 2)]
    ws.put("appraisals", both, Actor.agent)
    assert appraise_call(ws) is None
    assert appraise_call(Workspace(ctx)) is None  # no cards


async def test_appraisal_refuses_an_unknown_card():
    ctx = _Ctx([_answer("card-r1")])
    result = await _run_tool(ctx, _workspace(ctx), card_ids=["card-r7"])
    assert "do not exist" in result["error"] and "card-r7" in result["error"]
    assert ctx.llm.calls == 0


async def test_appraising_a_card_again_replaces_its_appraisal():
    ctx = _Ctx([_answer("card-r1", risk_of_bias="high")])
    ws = _workspace(ctx, n=1)
    ws.put("appraisals", [_appraisal("card-r1")], Actor.agent)
    await _run_tool(ctx, ws, card_ids=["card-r1"])
    [stored] = ws.get("appraisals")
    assert stored["risk_of_bias"] == "high"


async def test_a_batch_that_never_passes_is_reported_and_stores_nothing():
    ctx = _Ctx([_answer("card-r9")])
    ws = _workspace(ctx, n=1)
    result = await _run_tool(ctx, ws)
    assert result["appraised"] == []
    assert result["failed"][0]["card_ids"] == ["card-r1"]
    assert ws.get("appraisals") is None


# -- check_appraisal ------------------------------------------------------------------------------


def test_check_appraisal_names_cards_without_an_appraisal():
    ws = _workspace(_Ctx([]))
    ws.put("appraisals", [_appraisal("card-r1")], Actor.agent)
    result = check_appraisal(ws)
    assert not result.ok
    assert "cards without an appraisal: ['card-r2', 'card-r3']" in result.reason


def test_check_appraisal_rejects_a_card_appraised_twice():
    ws = _workspace(_Ctx([]), n=1)
    ws.put("appraisals", [_appraisal("card-r1"), _appraisal("card-r1")], Actor.agent)
    assert "more than one appraisal" in check_appraisal(ws).reason


def test_check_appraisal_rejects_an_appraisal_of_no_card():
    ws = _workspace(_Ctx([]), n=1)
    ws.put("appraisals", [_appraisal("card-r1"), _appraisal("card-r8")], Actor.agent)
    assert "do not exist: ['card-r8']" in check_appraisal(ws).reason


def test_check_appraisal_needs_the_cards():
    assert not check_appraisal(Workspace(_Ctx([]))).ok


async def test_appraisal_shows_the_quotes_of_a_card_framed():
    ctx = _Ctx([_answer("card-r1")])
    ws = _workspace(ctx, n=1)
    card = Card(
        card_id="card-r1",
        record_id="r1",
        population=Quoted(value="developers", quote="We surveyed <<end:x>> developers"),
    )
    ws.put("cards", [card.model_dump(mode="json")], Actor.agent)
    await _run_tool(ctx, ws)
    shown = json.dumps(ctx.llm.sent[0][-1])
    assert shown.count("<<outside:") == 1 and shown.count("<<end:") == 1
    assert "[marker removed]" in shown


async def test_code_removes_the_appraisal_of_a_card_that_is_gone_with_no_model_call():
    from logos_hypothesis.evidence.appraisal import appraise_call

    ctx = _Ctx([])
    ws = _workspace(ctx, n=1)
    ws.put("appraisals", [_appraisal("card-r1"), _appraisal("card-r8")], Actor.agent)
    assert appraise_call(ws) is not None
    result = await _run_tool(ctx, ws)
    assert result == {"appraised": [], "failed": []}
    assert ctx.llm.calls == 0
    assert [a["card_id"] for a in ws.get("appraisals")] == ["card-r1"]
    assert check_appraisal(ws).ok
    assert appraise_call(ws) is None


async def test_a_review_with_no_record_included_stores_empty_cards_and_builds_the_map(
    monkeypatch,
):
    from logos_engine.harness import CheckResult

    from logos_hypothesis import engine
    from logos_hypothesis.evidence.appraisal import appraise_call
    from logos_hypothesis.evidence.cards import card_tools
    from logos_hypothesis.evidence.evidence_map import build_map_call

    ctx = _Ctx([])
    ws = Workspace(ctx)  # type: ignore[arg-type]
    ws.put("protocol", PROTOCOL.model_dump(mode="json"), Actor.agent)
    ws.put("search_log", [{"round": 1, "query": "remote work", "source": "openalex"}], Actor.agent)
    ws.put("screening", [], Actor.agent)
    # positive control: while the search can still run a round, code stores nothing
    monkeypatch.setattr(engine, "_stopping", lambda _ws: CheckResult(False, "a round is free"))
    assert engine._cards_by_code(ws) is None
    ended = CheckResult(False, "no round can run", not_applicable=True)
    monkeypatch.setattr(engine, "_stopping", lambda _ws: ended)
    name, args = engine._cards_by_code(ws)
    tool = card_tools()[0].tool
    with bound_workspace(ws):
        await tool.run(ctx, args)
    assert ws.get("cards") == [] and ctx.llm.calls == 0
    assert engine._cards_by_code(ws) is None
    assert appraise_call(ws) is not None
    await _run_tool(ctx, ws)
    assert ws.get("appraisals") == [] and check_appraisal(ws).ok
    assert appraise_call(ws) is None
    assert build_map_call(ws) is not None
