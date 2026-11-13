"""Screening: eligibility decisions, the second and third screener, kappa and the contract check."""

import asyncio
import json
import threading
import time
from typing import Any

import pytest
from logos_engine import UsageMeter
from logos_engine.agent import Reply
from logos_engine.budget import TokenBudget
from logos_engine.harness import Actor, Workspace, bound_workspace
from logos_engine.host import claim
from logos_engine.testing import tool_reply

from logos_hypothesis.engine import build_spec
from logos_hypothesis.evidence.models import (
    Concept,
    ExclusionReason,
    Peco,
    Protocol,
    Record,
    Screening,
    ScreeningDecision,
)
from logos_hypothesis.evidence.screening import (
    SCREEN,
    SCREEN_PROGRESS,
    ScreenArgs,
    _Answer,
    _Decision,
    _problems,
    agreement_restrictions,
    check_screening,
    cohen_kappa,
    screening_tools,
)
from logos_hypothesis.literature.models import Paper, SearchReport
from logos_hypothesis.settings import HypothesisSettings


class ScriptedLLM:
    max_tokens = 1

    def __init__(self, replies: list[Reply]):
        self.replies = replies
        self.calls = 0
        self.tasks: list[dict[str, Any]] = []
        self.systems: list[str] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        self.systems.append(messages[0]["content"])
        self.tasks.append(json.loads(messages[1]["content"]))
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply


class Ctx:
    """The parts of a run context a call uses, with one scripted model per role."""

    engine_key = "hypothesis"

    def __init__(self, stage: list[Reply], review: list[Reply] | None = None, **settings: Any):
        self.llms = {"stage": ScriptedLLM(stage), "review": ScriptedLLM(review or [])}
        self.budget = TokenBudget(1_000_000, name="stage")
        self.usage = UsageMeter(budget=self.budget)
        self.settings = HypothesisSettings(**settings)
        self.writes: dict[str, Any] = {}
        self.events: list[tuple[str, dict[str, Any]]] = []
        self._keys: dict[str, int] = {}
        self._lock = threading.Lock()

    @property
    def llm_calls(self) -> int:
        return sum(m.calls for m in self.llms.values())

    def llm_tools(self, role: str) -> ScriptedLLM:
        return self.llms[role]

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


def answer(*decisions: tuple[str, bool, float, str | None]) -> Reply:
    return tool_reply(
        (
            "finish",
            {
                "decisions": [
                    {"record_id": i, "include": inc, "score": s, "reason": r}
                    for i, inc, s, r in decisions
                ]
            },
        )
    )


def protocol(locked: bool = True) -> dict:
    return Protocol(
        version=1,
        question="Does remote work change pay?",
        peco=Peco(
            population="developers", exposure="remote work", comparator="on site", outcome="pay"
        ),
        exposures=[Concept(key="remote", label="Remote work")],
        outcomes=[Concept(key="pay", label="Pay")],
        inclusion=["empirical study"],
        exclusion=["opinion piece"],
        sources=["openalex"],
        search_strings=["remote work pay"],
        locked=locked,
    ).model_dump(mode="json")


def record(record_id: str, abstract: str = "An empirical study.", doi: str = "") -> dict:
    return Record(
        record_id=record_id,
        title=f"Title {record_id}",
        abstract=abstract,
        year=2020,
        doi=doi,
        found_in_round=1,
    ).model_dump(mode="json")


def workspace(ctx: Ctx, records: list[dict]) -> Workspace:
    ws = Workspace(ctx)
    ws.put("protocol", protocol(), Actor.code)
    ws.put("records", records, Actor.code)
    return ws


class FakeLiterature:
    """The other sources: a lookup by DOI answers with the papers it was given."""

    def __init__(self, papers: list[Paper] | None = None):
        self.papers = papers or []
        self.asked: list[list[str]] = []

    async def lookup(self, dois: list[str]) -> SearchReport:
        self.asked.append(list(dois))
        return SearchReport(papers=self.papers)


async def run(
    ctx: Ctx,
    ws: Workspace,
    ids: list[str] | None = None,
    literature: FakeLiterature | None = None,
) -> dict:
    port = literature or FakeLiterature()
    tool = screening_tools(lambda _ctx: port)[0].tool
    with bound_workspace(ws):
        return await tool.run(ctx, ScreenArgs(record_ids=ids or []))


def test_code_screens_when_a_record_has_no_screening_for_the_current_criteria():
    from logos_hypothesis.evidence.screening import screen_call

    ctx = Ctx([])
    ws = workspace(ctx, [record("r1"), record("r2")])
    name, args = screen_call(ws)
    assert name == "screen" and args.record_ids == []
    ws.put("screening", [screening("r1", [decision("r1", True)])], Actor.code)
    assert screen_call(ws) is not None  # r2 has none
    ws.put(
        "screening",
        [screening(r, [decision(r, True)]) for r in ("r1", "r2")],
        Actor.code,
    )
    assert screen_call(ws) is None
    ws.put("protocol", protocol(locked=False), Actor.code)
    assert screen_call(Workspace(ctx)) is None  # no protocol
    ws.put("screening", [], Actor.code)
    assert screen_call(ws) is None  # an unlocked protocol is not screened against


def decision(record_id, include, score=0.9, reason=None, screener="first"):
    return ScreeningDecision(
        record_id=record_id, screener=screener, include=include, score=score, reason=reason
    )


def screening(record_id, decisions, include=True, reason=None, title_only=False) -> dict:
    return Screening(
        record_id=record_id,
        decisions=decisions,
        title_only=title_only,
        include=include,
        reason=reason,
    ).model_dump(mode="json")


# -- the tool -------------------------------------------------------------------------------------


def test_the_tool_is_one_screen_tool_on_the_screen_action():
    [ht] = screening_tools(lambda _ctx: FakeLiterature())
    assert ht.tool.name == "screen" and ht.action == SCREEN.name == "hypothesis.screen"


async def test_a_record_without_abstract_and_without_doi_is_read_on_its_title_and_never_included():
    ctx = Ctx([answer(("r1", True, 0.6, None))])
    ws = workspace(ctx, [record("r1", abstract="  ")])
    lit = FakeLiterature()
    result = await run(ctx, ws, literature=lit)
    assert lit.asked == []
    task = ctx.llms["stage"].tasks[0]["records"][0]
    assert "Title r1" in task["title"] and task["record_id"] == "r1"
    assert ctx.llms["review"].calls == 0
    [s] = ws.get("screening")
    assert s["title_only"] is True and s["include"] is False and s["reason"] == "no_abstract"
    assert [d["include"] for d in s["decisions"]] == [True]
    assert result["title_only"] == 1 and result["included"] == 0
    assert check_screening(ws).ok


async def test_a_retracted_record_is_excluded_by_code_and_never_shown_to_a_screener():
    ctx = Ctx([answer(("r1", True, 0.9, None))], [answer(("r1", True, 0.9, None))])
    kept = record("r1")
    gone = {**record("r2"), "is_retracted": True}
    ws = workspace(ctx, [gone, kept])
    result = await run(ctx, ws)
    by_id = {s["record_id"]: s for s in ws.get("screening")}
    assert by_id["r2"]["include"] is False and by_id["r2"]["reason"] == "retracted"
    assert by_id["r1"]["include"] is True
    assert [r["record_id"] for r in ctx.llms["stage"].tasks[0]["records"]] == ["r1"]
    assert "retracted" not in ctx.llms["stage"].tasks[0]["exclusion_reasons"]
    assert result["excluded"] == 1
    assert check_screening(ws).ok  # one decision is enough for a record code excluded


def test_a_screener_cannot_give_retracted_as_a_reason():
    problems = _problems(
        _Answer(
            decisions=[_Decision(record_id="r1", include=False, score=0.1, reason="retracted")]
        ),
        ["r1"],
    )
    assert problems and "not one of" in problems[0]


async def test_a_title_that_does_not_fit_gives_the_screeners_own_reason():
    ctx = Ctx([answer(("r1", False, 0.9, "wrong_population"))])
    ws = workspace(ctx, [record("r1", abstract="")])
    await run(ctx, ws)
    [s] = ws.get("screening")
    assert s["title_only"] is True and s["include"] is False
    assert s["reason"] == "wrong_population"


async def test_another_source_gives_the_abstract_of_a_record_that_has_none():
    ctx = Ctx(
        [answer(("r1", True, 0.9, None))],
        [answer(("r1", True, 0.9, None))],
    )
    ws = workspace(ctx, [record("r1", abstract="", doi="10.1/ABC")])
    lit = FakeLiterature([Paper(paper_id="", title="T", doi="10.1/abc", abstract="Found text.")])
    result = await run(ctx, ws, literature=lit)
    assert lit.asked == [["10.1/ABC"]] and result["abstracts_found_by_doi"] == 1
    assert ws.get("records")[0]["abstract"] == "Found text."
    shown = ctx.llms["stage"].tasks[0]["records"][0]["abstract"]
    assert "Found text." in shown
    [s] = ws.get("screening")
    assert s["title_only"] is False and s["include"] is True and len(s["decisions"]) == 2


async def test_a_lookup_that_finds_no_abstract_leaves_the_record_on_its_title():
    ctx = Ctx([answer(("r1", True, 0.9, None))])
    ws = workspace(ctx, [record("r1", abstract="", doi="10.1/abc")])
    lit = FakeLiterature([Paper(paper_id="", title="T", doi="10.1/abc", abstract=" ")])
    result = await run(ctx, ws, literature=lit)
    assert result["abstracts_found_by_doi"] == 0 and result["title_only"] == 1
    assert ws.get("screening")[0]["title_only"] is True


async def test_every_record_of_a_small_review_has_a_second_screener_even_when_the_first_is_sure():
    ctx = Ctx(
        [answer(("r1", True, 0.95, None), ("r2", False, 0.05, "wrong_design"))],
        [answer(("r1", True, 0.9, None), ("r2", False, 0.1, "wrong_design"))],
    )
    ws = workspace(ctx, [record("r1"), record("r2")])
    got = await run(ctx, ws)
    assert [len(s["decisions"]) for s in ws.get("screening")] == [2, 2]
    assert got["kappa"] == 1.0 and got["dual_screened_all"] is True
    assert check_screening(ws).ok


async def test_the_batch_size_splits_the_first_screener_calls():
    ctx = Ctx(
        [answer(("r1", True, 0.9, None), ("r2", True, 0.9, None)), answer(("r3", True, 0.9, None))],
        [answer(("r1", True, 0.9, None), ("r2", True, 0.9, None)), answer(("r3", True, 0.9, None))],
        screening_batch=2,
        # one batch at a time: the scripted replies answer in the order of the calls
        screening_concurrency=1,
    )
    ws = workspace(ctx, [record("r1"), record("r2"), record("r3")])
    await run(ctx, ws)
    assert ctx.llms["stage"].calls == 2
    assert [r["record_id"] for r in ctx.llms["stage"].tasks[0]["records"]] == ["r1", "r2"]
    # each stored batch tells the researcher how far the screening is
    progress = [p for kind, p in ctx.events if kind == SCREEN_PROGRESS]
    assert [(p["done"], p["total"]) for p in progress] == [(2, 3), (3, 3)]
    assert SCREEN_PROGRESS in build_spec().activity_types


async def test_the_task_shows_the_protocol_and_the_fixed_reasons_and_the_system_names_the_rules():
    ctx = Ctx([answer(("r1", True, 0.9, None))], [answer(("r1", True, 0.9, None))])
    ws = workspace(ctx, [record("r1")])
    await run(ctx, ws)
    task = ctx.llms["stage"].tasks[0]
    assert task["question"] == "Does remote work change pay?"
    assert task["inclusion"] == ["empirical study"] and task["exclusion"] == ["opinion piece"]
    assert task["peco"]["exposure"] == "remote work"
    assert set(task["exclusion_reasons"]) == {r.value for r in ExclusionReason} - {"retracted"}
    outside, text, end = task["records"][0]["abstract"].splitlines()
    assert text == "An empirical study."
    assert outside.startswith("<<outside:") and end == outside.replace("outside", "end")
    system = ctx.llms["stage"].systems[0]
    assert "reason is required" in system and "must be null" in system
    assert "abstract is empty" in system and "title alone" in system
    assert "confidence in your own decision" in system


async def test_a_disagreement_adds_a_third_decision_that_wins():
    ctx = Ctx(
        [answer(("r1", True, 0.55, None))],
        [answer(("r1", False, 0.4, "wrong_design")), answer(("r1", False, 0.2, "wrong_outcome"))],
    )
    ws = workspace(ctx, [record("r1")])
    result = await run(ctx, ws)
    [s] = ws.get("screening")
    assert [d["screener"] for d in s["decisions"]] == ["first", "second", "third"]
    assert s["include"] is False and s["reason"] == "wrong_outcome"
    assert result["third_screener"] == 1
    review = ctx.llms["review"]
    shown = review.tasks[1]["records"][0]["earlier_decisions"]
    assert [d["include"] for d in shown] == [True, False]
    assert review.systems[1] != review.systems[0] and "settle a disagreement" in review.systems[1]


async def test_kappa_is_written_over_all_pairs_so_far():
    ctx = Ctx(
        [
            answer(("r1", True, 0.55, None), ("r2", False, 0.45, "wrong_design")),
            answer(("r3", True, 0.55, None)),
        ],
        [
            answer(("r1", True, 0.9, None), ("r2", False, 0.1, "wrong_design")),
            answer(("r3", False, 0.1, "wrong_design")),
            answer(("r3", False, 0.1, "wrong_design")),
        ],
    )
    ws = workspace(ctx, [record("r1"), record("r2"), record("r3")])
    await run(ctx, ws, ["r1", "r2"])
    assert ws.get("kappa") == 1.0
    await run(ctx, ws, ["r3"])
    # pairs: (T,T) (F,F) (T,F): po 2/3, pe = 2/3*1/3 + 1/3*2/3 = 4/9, kappa 0.4
    assert ws.get("kappa") == pytest.approx(0.4)
    assert len(ws.get("screening")) == 3


async def test_after_an_amendment_of_the_criteria_every_record_is_screened_again():
    ctx = Ctx(
        [
            answer(("r1", False, 0.05, "wrong_population"), ("r2", False, 0.05, "wrong_design")),
            answer(("r1", True, 0.95, None), ("r2", False, 0.05, "wrong_design")),
        ],
        [
            answer(("r1", False, 0.05, "wrong_population"), ("r2", False, 0.05, "wrong_design")),
            answer(("r1", True, 0.95, None), ("r2", False, 0.05, "wrong_design")),
        ],
    )
    ws = workspace(ctx, [record("r1"), record("r2")])
    await run(ctx, ws)
    amended = {**protocol(), "version": 2, "inclusion": ["empirical study of any workforce"]}
    ws.put("protocol", {**amended, "locked": False}, Actor.agent)
    assert "lock it and screen again" in check_screening(ws).reason
    ws.put("protocol", amended, Actor.agent)
    assert "screened against older eligibility criteria" in check_screening(ws).reason
    await run(ctx, ws)
    stored = ws.get("screening")
    assert [(s["record_id"], s["protocol_version"], s["include"]) for s in stored] == [
        ("r1", 2, True),
        ("r2", 2, False),
    ]
    assert check_screening(ws).ok
    assert ws.get("prisma")["screened"] == 2 and ws.get("prisma")["included"] == 1


async def test_an_amendment_the_screener_never_sees_keeps_every_screening():
    ctx = Ctx([answer(("r1", True, 0.95, None))], [answer(("r1", True, 0.95, None))])
    ws = workspace(ctx, [record("r1")])
    await run(ctx, ws)
    first = protocol()
    renamed = [{**first["outcomes"][0], "label": "another name for the outcome"}]
    ws.put("protocol", {**first, "version": 2, "outcomes": renamed}, Actor.agent)
    assert check_screening(ws).ok
    assert "already has a screening" in (await run(ctx, ws))["error"]


async def test_the_tool_refuses_a_missing_or_unlocked_protocol():
    ctx = Ctx([])
    ws = Workspace(ctx)
    ws.put("records", [record("r1")], Actor.code)
    assert "no protocol" in (await run(ctx, ws))["error"]
    ws.put("protocol", protocol(locked=False), Actor.code)
    assert "not locked" in (await run(ctx, ws))["error"]
    assert ctx.llm_calls == 0


async def test_the_tool_refuses_an_unknown_id_and_an_already_screened_record():
    ctx = Ctx([answer(("r1", True, 0.9, None))], [answer(("r1", True, 0.9, None))])
    ws = workspace(ctx, [record("r1")])
    assert "r9" in (await run(ctx, ws, ["r9"]))["error"]
    await run(ctx, ws)
    assert "already screened" in (await run(ctx, ws, ["r1"]))["error"]
    assert "already has a screening" in (await run(ctx, ws))["error"]


async def test_a_screener_that_never_answers_validly_returns_an_error_and_writes_nothing():
    ctx = Ctx([answer(("r1", False, 0.1, None))])  # an exclusion without a reason, every try
    ws = workspace(ctx, [record("r1")])
    result = await run(ctx, ws)
    assert "first screener" in result["error"]
    assert ws.get("screening") is None


# -- the finish check -----------------------------------------------------------------------------


def problems(ids: list[str], *decisions: tuple[str, bool, str | None]) -> list[str]:
    answer_ = _Answer(
        decisions=[
            _Decision(record_id=i, include=inc, score=0.5, reason=r) for i, inc, r in decisions
        ]
    )
    return _problems(answer_, ids)


def test_the_finish_check_accepts_a_complete_valid_answer():
    assert problems(["a", "b"], ("a", True, None), ("b", False, "wrong_design")) == []


def test_the_finish_check_rejects_a_missing_record():
    [p] = problems(["a", "b"], ("a", True, None))
    assert "no decision" in p and "b" in p


def test_the_finish_check_rejects_an_extra_record():
    [p] = problems(["a"], ("a", True, None), ("z", True, None))
    assert "not shown" in p and "z" in p


def test_the_finish_check_rejects_an_exclusion_without_a_reason():
    [p] = problems(["a"], ("a", False, None))
    assert "needs a reason" in p


def test_the_finish_check_rejects_a_reason_outside_the_list():
    [p] = problems(["a"], ("a", False, "boring"))
    assert "not one of" in p


def test_the_finish_check_rejects_an_inclusion_with_a_reason():
    [p] = problems(["a"], ("a", True, "wrong_design"))
    assert "must be null" in p


# -- kappa ----------------------------------------------------------------------------------------


def test_kappa_of_perfect_agreement_is_one():
    assert cohen_kappa([(True, True), (False, False), (True, True), (False, False)]) == 1.0


def test_kappa_of_a_known_table():
    # 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no: po 0.7, pe 0.5, kappa 0.4
    pairs = [(True, True)] * 20 + [(True, False)] * 5 + [(False, True)] * 10 + [(False, False)] * 15
    assert cohen_kappa(pairs) == pytest.approx(0.4)


def test_kappa_of_complete_disagreement_is_negative():
    assert cohen_kappa([(True, False), (False, True)]) == -1.0


def test_kappa_is_none_for_fewer_than_two_pairs():
    assert cohen_kappa([]) is None and cohen_kappa([(True, True)]) is None


def test_kappa_is_none_when_chance_agreement_is_complete():
    assert cohen_kappa([(True, True), (True, True), (True, True)]) is None


# -- the contract check ---------------------------------------------------------------------------


def checked(
    records: list[dict], screenings: list[dict] | None, kappa: Any = "absent", limit: int = 300
) -> Any:
    ctx = Ctx([])
    ws = Workspace(ctx)
    ws.put("records", records, Actor.code)
    ws.put("screening_dual_limit", limit, Actor.code)
    if screenings is not None:
        ws.put("screening", screenings, Actor.code)
    if kappa != "absent":
        ws.put("kappa", kappa, Actor.code)
    return check_screening(ws)


def two(record_id: str, first: bool = True, second: bool = True) -> dict:
    """A record with two independent decisions."""
    return screening(
        record_id,
        [
            decision(record_id, first, reason=None if first else "wrong_design"),
            decision(
                record_id, second, reason=None if second else "wrong_design", screener="second"
            ),
        ],
        include=second,
        reason=None if second else "wrong_design",
    )


def test_the_check_is_green_for_a_complete_dual_screening():
    assert checked([record("r1")], [two("r1")], 1.0).ok


def test_the_check_is_red_when_a_record_has_no_screening():
    result = checked([record("r1"), record("r2")], [two("r1")], None)
    assert not result.ok and "r2" in result.reason


def test_the_check_is_red_for_an_exclusion_without_a_reason():
    s = screening("r1", [decision("r1", False, reason="wrong_design")], include=False)
    result = checked([record("r1")], [s], None)
    assert not result.ok and "no reason" in result.reason and "r1" in result.reason


def test_a_small_review_with_one_record_decided_once_is_red():
    one = screening("r2", [decision("r2", True)])
    result = checked([record("r1"), record("r2")], [two("r1"), one], 1.0)
    assert not result.ok and "two screeners" in result.reason and "r2" in result.reason
    assert "r1" not in result.reason.split("have one:")[1]


def test_a_large_review_with_two_pairs_of_thirty_records_is_red():
    # 30 records, 2 with two decisions: 2 < ceil(0.2 * 30) = 6
    ids = [f"r{n}" for n in range(30)]
    screenings = [two(ids[0]), two(ids[1]), *(screening(i, [decision(i, True)]) for i in ids[2:])]
    result = checked([record(i) for i in ids], screenings, 1.0, limit=10)
    assert not result.ok and "2 of 30" in result.reason and "a fifth" in result.reason


def test_a_large_review_with_a_fifth_screened_twice_is_green():
    ids = [f"r{n}" for n in range(30)]
    screenings = [two(i) if n < 6 else screening(i, [decision(i, True)]) for n, i in enumerate(ids)]
    assert checked([record(i) for i in ids], screenings, 1.0, limit=10).ok


def test_the_check_is_green_when_every_record_is_screened_twice_and_agreement_is_low():
    # kappa 0.5 is under the target of 0.8, and the screeners cannot be asked again.
    ctx = Ctx([])
    ws = Workspace(ctx)
    ids = ["r1", "r2", "r3", "r4"]
    ws.put("records", [record(i) for i in ids], Actor.code)
    ws.put("screening_dual_limit", 300, Actor.code)
    ws.put("screening_kappa_target", 0.8, Actor.code)
    # first yes on r1 r2, no on r3 r4; second yes on r1 r3, no on r2 r4: po 0.5, pe 0.5, kappa 0
    ws.put(
        "screening",
        [
            two("r1", True, True),
            two("r2", True, False),
            two("r3", False, True),
            two("r4", False, False),
        ],
        Actor.code,
    )
    ws.put(
        "kappa",
        cohen_kappa([(True, True), (True, False), (False, True), (False, False)]),
        Actor.code,
    )
    assert check_screening(ws).ok
    assert "below the target" in " ".join(agreement_restrictions(ws))


def test_a_record_read_on_its_title_alone_needs_no_second_screener():
    s = screening(
        "r1",
        [decision("r1", True)],
        include=False,
        reason="no_abstract",
        title_only=True,
    )
    assert checked([record("r1", abstract="")], [s], None).ok


def test_the_check_is_red_when_kappa_was_never_written():
    result = checked([record("r1")], [two("r1")])
    assert not result.ok and "kappa" in result.reason


def test_the_check_is_red_when_kappa_is_empty_but_two_records_have_two_decisions():
    screenings = [two("r1", True, True), two("r2", False, True)]
    result = checked([record("r1"), record("r2")], screenings, None)
    assert not result.ok and "kappa" in result.reason
    assert checked([record("r1"), record("r2")], screenings, 0.0).ok


async def test_new_search_strings_keep_the_screening_and_only_new_records_are_screened():
    ctx = Ctx(
        [
            answer(("r1", True, 0.95, None)),
            answer(("r2", False, 0.05, "wrong_design")),
        ],
        [
            answer(("r1", True, 0.9, None)),
            answer(("r2", False, 0.1, "wrong_design")),
        ],
    )
    ws = workspace(ctx, [record("r1")])
    await run(ctx, ws)
    amended = {**protocol(), "version": 2, "search_strings": ["remote work salary"]}
    ws.put("protocol", amended, Actor.agent)
    assert check_screening(ws).ok
    ws.put("records", [record("r1"), record("r2")], Actor.code)
    got = await run(ctx, ws)
    assert got["screened"] == 1 and ctx.llms["stage"].calls == 2
    stored = ws.get("screening")
    assert [(s["record_id"], s["protocol_version"]) for s in stored] == [("r1", 1), ("r2", 2)]
    assert check_screening(ws).ok


# -- large reviews and low agreement -------------------------------------------------------------


def _large_review_ctx(escalates: bool, **settings: Any) -> Ctx:
    # Six records, a limit of zero: the second screener decides r1 and r6 (every fifth, from the
    # first) and disagrees on both, so kappa is -1. Then it decides r2 to r5, and the third
    # screener settles r1 and r6.
    first = answer(
        ("r1", True, 0.9, None),
        ("r2", False, 0.1, "wrong_design"),
        ("r3", True, 0.95, None),
        ("r4", False, 0.05, "wrong_design"),
        ("r5", True, 0.9, None),
        ("r6", False, 0.1, "wrong_design"),
    )
    second = answer(("r1", False, 0.1, "wrong_design"), ("r6", True, 0.9, None))
    rest = answer(
        ("r2", False, 0.1, "wrong_design"),
        ("r3", True, 0.9, None),
        ("r4", False, 0.1, "wrong_design"),
        ("r5", True, 0.9, None),
    )
    thirds = [answer(("r1", True, 0.9, None)), answer(("r6", False, 0.1, "wrong_design"))]
    return Ctx(
        [first],
        [second, rest, *thirds] if escalates else [second, *thirds],
        screening_dual_limit=0,
        **settings,
    )


def _six() -> list[dict]:
    return [record(f"r{i}") for i in range(1, 7)]


async def test_a_large_review_screens_every_fifth_record_twice_and_all_when_kappa_is_low():
    ctx = _large_review_ctx(True, screening_kappa_target=0.8)
    ws = workspace(ctx, _six())
    got = await run(ctx, ws)
    stored = {s["record_id"]: s for s in ws.get("screening")}
    assert got["dual_screened_all"] is True and got["kappa_target"] == 0.8
    assert [r["record_id"] for r in ctx.llms["review"].tasks[0]["records"]] == ["r1", "r6"]
    assert [r["record_id"] for r in ctx.llms["review"].tasks[1]["records"]] == [
        "r2",
        "r3",
        "r4",
        "r5",
    ]
    assert all(len(s["decisions"]) >= 2 for s in stored.values())
    assert check_screening(ws).ok


async def test_a_large_review_at_the_target_leaves_the_other_records_to_one_screener():
    ctx = _large_review_ctx(False, screening_kappa_target=-1.0)
    ws = workspace(ctx, _six())
    got = await run(ctx, ws)
    stored = {s["record_id"]: s for s in ws.get("screening")}
    assert got["dual_screened_all"] is False
    assert [r["record_id"] for r in ctx.llms["review"].tasks[0]["records"]] == ["r1", "r6"]
    assert all(len(stored[i]["decisions"]) == 1 for i in ("r2", "r3", "r4", "r5"))
    assert check_screening(ws).ok  # 2 of 6 is more than a fifth


async def test_the_published_agreement_names_the_target_and_the_counts():
    ctx = _large_review_ctx(True, screening_kappa_target=0.8)
    ws = workspace(ctx, _six())
    await run(ctx, ws)
    [line] = agreement_restrictions(ws)
    # r1 and r6 end on the third screener's side, but the pairs are first against second: r1 yes
    # against no, r6 no against yes, and the four others agree (r3 r5 both yes; r2 r4 both no).
    assert "6 of 6 records" in line and "both included 2" in line and "both excluded 2" in line
    assert "only the first included 1" in line and "only the second included 1" in line
    # po 4/6, first yes 3/6, second yes 3/6, pe 0.5: kappa (0.6667 - 0.5) / 0.5 = 0.33
    assert "kappa 0.33, target 0.80, below the target" in line


def test_a_review_with_no_pairs_says_so():
    ws = workspace(Ctx([]), [record("r1")])
    ws.put("screening", [screening("r1", [decision("r1", True)])], Actor.code)
    assert agreement_restrictions(ws) == [
        "Screening agreement: no record was screened by two screeners."
    ]


async def test_the_titles_of_records_read_on_a_title_alone_are_published():
    ctx = Ctx([answer(("r1", True, 0.6, None))])
    ws = workspace(ctx, [record("r1", abstract="")])
    await run(ctx, ws)
    [line] = agreement_restrictions(ws)
    assert "1 records" in line and "Title r1" in line and "title alone" in line


# -- kappa against hand-computed 2x2 tables -------------------------------------------------------


def _table(both_yes: int, only_first: int, only_second: int, both_no: int):
    return (
        [(True, True)] * both_yes
        + [(True, False)] * only_first
        + [(False, True)] * only_second
        + [(False, False)] * both_no
    )


def test_kappa_of_the_planted_run_table():
    # Both yes 111, first yes second no 4, first no second yes 48, both no 82; n = 245.
    # po = 193/245; first yes = 115/245; second yes = 159/245;
    # pe = (115 * 159 + 130 * 86) / 245^2 = 29465 / 60025; po = 47285 / 60025;
    # kappa = (47285 - 29465) / (60025 - 29465) = 17820 / 30560 = 0.5831
    assert cohen_kappa(_table(111, 4, 48, 82)) == pytest.approx(0.58311, abs=1e-4)


def test_kappa_of_a_balanced_table_with_two_disagreement_cells():
    # 30, 10, 10, 50; n = 100: po 0.8; first yes 0.4; second yes 0.4; pe = 0.16 + 0.36 = 0.52;
    # kappa = 0.28 / 0.48 = 0.5833
    assert cohen_kappa(_table(30, 10, 10, 50)) == pytest.approx(0.58333, abs=1e-4)


def test_kappa_of_a_small_table():
    # 9, 1, 2, 8; n = 20: po 0.85; first yes 10/20; second yes 11/20;
    # pe = 0.5 * 0.55 + 0.5 * 0.45 = 0.5; kappa = 0.35 / 0.5 = 0.7
    assert cohen_kappa(_table(9, 1, 2, 8)) == pytest.approx(0.7)


async def test_a_failed_batch_keeps_the_finished_batch_and_a_later_call_screens_the_rest():
    ctx = Ctx(
        [
            answer(("r1", True, 0.9, None), ("r2", False, 0.1, "wrong_design")),
            answer(("r3", False, 0.1, None)),  # an exclusion without a reason, every try
        ],
        [answer(("r1", True, 0.9, None), ("r2", False, 0.1, "wrong_design"))],
        screening_batch=2,
        # one batch at a time: the scripted replies answer in the order of the calls
        screening_concurrency=1,
    )
    ws = workspace(ctx, [record("r1"), record("r2"), record("r3")])
    result = await run(ctx, ws)
    assert "first screener" in result["error"]
    assert result["screened"] == 2 and result["left"] == 1
    assert [s["record_id"] for s in ws.get("screening")] == ["r1", "r2"]
    assert ws.get("kappa") == 1.0
    assert ws.get("prisma")["screened"] == 2
    ctx.llms["stage"].replies = [answer(("r3", True, 0.9, None))]
    ctx.llms["stage"].calls = 0
    ctx.llms["review"].replies = [answer(("r3", True, 0.9, None))]
    ctx.llms["review"].calls = 0
    later = await run(ctx, ws)
    assert [r["record_id"] for r in ctx.llms["stage"].tasks[-1]["records"]] == ["r3"]
    assert later["screened"] == 1 and len(ws.get("screening")) == 3


# -- the round cap, the budget stop and concurrent batches ----------------------------------------


class AnsweringLLM:
    """A screener that includes every record it is shown. It counts the calls in flight at once,
    and each call reports ``usage`` tokens."""

    max_tokens = 1

    def __init__(self, usage: tuple[int, int] = (10, 5), pause: float = 0.0):
        self.usage = usage
        self.pause = pause
        self.shown: list[list[str]] = []
        self.in_flight = 0
        self.most_in_flight = 0
        self._lock = threading.Lock()

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        ids = [r["record_id"] for r in json.loads(messages[1]["content"])["records"]]
        with self._lock:
            self.shown.append(ids)
            self.in_flight += 1
            self.most_in_flight = max(self.most_in_flight, self.in_flight)
        time.sleep(self.pause)
        with self._lock:
            self.in_flight -= 1
        decisions = [{"record_id": i, "include": True, "score": 0.9, "reason": None} for i in ids]
        return tool_reply(("finish", {"decisions": decisions}), usage=self.usage)


def answering_ctx(llm: AnsweringLLM, review: AnsweringLLM | None = None, **settings: Any) -> Ctx:
    ctx = Ctx([], **settings)
    ctx.llms = {"stage": llm, "review": review or llm}
    return ctx


def ranked_review(queries: int, per_query: int) -> tuple[list[dict], dict[str, list[str]]]:
    """Records stored query by query, and the rank of each record in its query."""
    ranks = {f"q{q}": [f"q{q}-r{n}" for n in range(per_query)] for q in range(queries)}
    return [record(i) for ids in ranks.values() for i in ids], ranks


def log_of(ranks: dict[str, list[str]]) -> list[dict]:
    return [
        {"round": 1, "query": q, "source": "openalex", "date": "2026-11-06", "hits": len(ids)}
        for q, ids in ranks.items()
    ]


async def test_a_round_of_a_thousand_records_screens_the_cap_and_reaches_every_query():
    from logos_hypothesis.evidence.screening import screen_call
    from logos_hypothesis.evidence.search import check_prisma, check_stopping

    llm = AnsweringLLM()
    ctx = answering_ctx(llm, max_screened_per_round=200)
    records, ranks = ranked_review(50, 20)
    ws = workspace(ctx, records)
    ws.put("search_ranks", ranks, Actor.code)
    ws.put("search_log", log_of(ranks), Actor.code)
    got = await run(ctx, ws)
    screened = {s["record_id"] for s in ws.get("screening")}
    # the top four hits of each of the fifty queries, not the first two hundred stored records
    assert screened == {f"q{q}-r{n}" for q in range(50) for n in range(4)}
    assert got["screened"] == 200 and got["not_screened_beyond_round_cap"] == 800
    prisma = ws.get("prisma")
    assert prisma["identified"] == 1000 and prisma["screened"] == 200
    assert prisma["not_screened"] == 800 and prisma["not_screened_by_reason"] == {"round_cap": 800}
    assert prisma["identified"] == (
        prisma["duplicates_removed"] + prisma["screened"] + prisma["not_screened"]
    )
    from logos_hypothesis.evidence.models import Prisma

    assert check_prisma(Prisma.model_validate(prisma), len(records)) == []
    assert check_screening(ws).ok and screen_call(ws) is None
    assert "already has a screening" in (await run(ctx, ws))["error"]
    assert "screen the records" not in check_stopping(ws, 2).reason
    [line] = [x for x in agreement_restrictions(ws) if x.startswith("Not screened")]
    assert "800 of the 1000" in line and "round cap of 200" in line


async def test_a_record_left_out_or_beyond_the_room_of_its_round_is_refused_by_id():
    ctx = answering_ctx(AnsweringLLM(), max_screened_per_round=2)
    records, ranks = ranked_review(1, 4)
    ws = workspace(ctx, records)
    ws.put("search_ranks", ranks, Actor.code)
    refused = await run(ctx, ws, ["q0-r0", "q0-r1", "q0-r2"])
    assert "may screen 2 more records" in refused["error"] and ws.get("screening") is None
    await run(ctx, ws)
    assert "left out of the screening" in (await run(ctx, ws, ["q0-r3"]))["error"]


async def test_a_budget_stop_keeps_the_screened_records_and_the_stage_goes_on_to_cards():
    from logos_hypothesis.evidence.cards import extract_call
    from logos_hypothesis.evidence.screening import screen_call

    # The first screener's first call spends half the stage's tokens, more than its 40% share.
    first, second = AnsweringLLM(usage=(500_000, 0)), AnsweringLLM()
    ctx = answering_ctx(first, second, screening_concurrency=1, search_budget_share=0.4)
    records = [record(f"r{n}") for n in range(30)]
    ws = workspace(ctx, records)
    got = await run(ctx, ws)
    assert len(first.shown) == 1  # the second and third batch never started
    assert [s["record_id"] for s in ws.get("screening")] == [f"r{n}" for n in range(10)]
    assert got["screened"] == 10 and "screening stopped" in got["stopped"]
    prisma = ws.get("prisma")
    assert prisma["not_screened"] == 20 and prisma["not_screened_by_reason"] == {"budget": 20}
    assert check_screening(ws).ok and screen_call(ws) is None
    assert extract_call(ws) is not None  # the included records go on to their cards
    [line] = [x for x in agreement_restrictions(ws) if x.startswith("Not screened")]
    assert "20 because the stage had spent its search share" in line


async def test_screening_batches_run_at_once_up_to_the_concurrency_setting():
    for concurrency in (4, 1):
        llm = AnsweringLLM(pause=0.05)
        ctx = answering_ctx(llm, screening_batch=2, screening_concurrency=concurrency)
        ws = workspace(ctx, [record(f"r{n}") for n in range(16)])
        got = await run(ctx, ws)
        assert got["screened"] == 16
        assert llm.most_in_flight == concurrency
        assert [s["record_id"] for s in ws.get("screening")] == [f"r{n}" for n in range(16)]


async def test_a_slow_batch_still_reports_how_far_the_screening_is():
    ctx = Ctx(
        [answer(("r1", True, 0.9, None))], [answer(("r1", True, 0.9, None))], progress_seconds=0.05
    )
    ask = ctx.llms["stage"].complete

    def slow(*args: Any, **kwargs: Any) -> Reply:
        time.sleep(0.4)  # a screener call that takes long
        return ask(*args, **kwargs)

    ctx.llms["stage"].complete = slow  # type: ignore[method-assign]
    ws = workspace(ctx, [record("r1")])
    await run(ctx, ws)
    progress = [(p["done"], p["running"]) for kind, p in ctx.events if kind == SCREEN_PROGRESS]
    # while the batch is out: nothing done, one running; then the stored batch
    assert progress[0] == (0, 1) and progress[-1] == (1, 0)


class SlowLiterature(FakeLiterature):
    async def lookup(self, dois: list[str]) -> SearchReport:
        await asyncio.sleep(0.3)  # the other sources answer slowly, or one DOI after another
        return await super().lookup(dois)


async def test_a_slow_lookup_of_abstracts_still_reports_how_far_the_screening_is():
    ctx = Ctx(
        [answer(("r1", True, 0.9, None))], [answer(("r1", True, 0.9, None))], progress_seconds=0.05
    )
    ws = workspace(ctx, [record("r1", abstract="", doi="10.1/abc")])
    lit = SlowLiterature([Paper(paper_id="", title="T", doi="10.1/abc", abstract="Found text.")])
    await run(ctx, ws, literature=lit)
    looking = [p for kind, p in ctx.events if kind == SCREEN_PROGRESS and "looking_up" in p]
    # one at the start and more while the lookup runs, far apart from the batch progress
    assert len(looking) >= 3 and all(p["looking_up"] == 1 for p in looking)
    progress = [p for kind, p in ctx.events if kind == SCREEN_PROGRESS]
    assert progress[-1]["done"] == 1 and "looking_up" not in progress[-1]
