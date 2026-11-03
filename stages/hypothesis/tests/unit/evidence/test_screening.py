"""Screening: eligibility decisions, the second and third screener, kappa and the contract check."""

import json
import threading
from typing import Any

import pytest
from logos_engine import UsageMeter
from logos_engine.agent import Reply
from logos_engine.budget import TokenBudget
from logos_engine.harness import Actor, Workspace, bound_workspace
from logos_engine.host import claim
from logos_engine.testing import tool_reply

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
    ScreenArgs,
    _Answer,
    _Decision,
    _problems,
    check_screening,
    cohen_kappa,
    sampled,
    screening_tools,
)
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
        # No dual-screened sample unless a test asks for one, so each test scripts every call.
        self.settings = HypothesisSettings(**{"screening_sample": 0.0, **settings})
        self.writes: dict[str, Any] = {}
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

    def emit(self, *args: Any, **kwargs: Any) -> None:
        return None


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


def record(record_id: str, abstract: str = "An empirical study.") -> dict:
    return Record(
        record_id=record_id,
        title=f"Title {record_id}",
        abstract=abstract,
        year=2020,
        found_in_round=1,
    ).model_dump(mode="json")


def workspace(ctx: Ctx, records: list[dict]) -> Workspace:
    ws = Workspace(ctx)
    ws.put("protocol", protocol(), Actor.code)
    ws.put("records", records, Actor.code)
    return ws


async def run(ctx: Ctx, ws: Workspace, ids: list[str] | None = None) -> dict:
    tool = screening_tools()[0].tool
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


def screening(record_id, decisions, near=False, include=True, reason=None) -> dict:
    return Screening(
        record_id=record_id,
        decisions=decisions,
        near_threshold=near,
        include=include,
        reason=reason,
    ).model_dump(mode="json")


# -- the tool -------------------------------------------------------------------------------------


def test_the_tool_is_one_screen_tool_on_the_screen_action():
    [ht] = screening_tools()
    assert ht.tool.name == "screen" and ht.action == SCREEN.name == "hypothesis.screen"


async def test_a_record_without_abstract_is_excluded_by_code_without_a_model_call():
    ctx = Ctx([])
    ws = workspace(ctx, [record("r1", abstract="  ")])
    result = await run(ctx, ws)
    assert ctx.llm_calls == 0
    [s] = ws.get("screening")
    assert s["include"] is False and s["reason"] == "no_abstract" and not s["near_threshold"]
    [d] = s["decisions"]
    assert d["screener"] == "first" and d["score"] == 0
    assert result["excluded"] == 1


async def test_a_retracted_record_is_excluded_by_code_and_never_shown_to_a_screener():
    ctx = Ctx([answer(("r1", True, 0.9, None))])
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


def test_a_screener_cannot_give_retracted_as_a_reason():
    problems = _problems(
        _Answer(
            decisions=[_Decision(record_id="r1", include=False, score=0.1, reason="retracted")]
        ),
        ["r1"],
    )
    assert problems and "not one of" in problems[0]


async def test_a_clear_batch_needs_no_review_model_and_kappa_is_none():
    ctx = Ctx([answer(("r1", True, 0.95, None), ("r2", False, 0.05, "wrong_design"))])
    ws = workspace(ctx, [record("r1"), record("r2")])
    await run(ctx, ws)
    assert ctx.llms["review"].calls == 0
    assert [s["include"] for s in ws.get("screening")] == [True, False]
    assert ws.get("screening")[1]["reason"] == "wrong_design"
    assert "kappa" in ws.names() and ws.get("kappa") is None


async def test_the_batch_size_splits_the_first_screener_calls():
    ctx = Ctx(
        [answer(("r1", True, 0.9, None), ("r2", True, 0.9, None)), answer(("r3", True, 0.9, None))],
        screening_batch=2,
    )
    ws = workspace(ctx, [record("r1"), record("r2"), record("r3")])
    await run(ctx, ws)
    assert ctx.llms["stage"].calls == 2
    assert [r["record_id"] for r in ctx.llms["stage"].tasks[0]["records"]] == ["r1", "r2"]


async def test_the_task_shows_the_protocol_and_the_fixed_reasons_and_the_system_names_the_rules():
    ctx = Ctx([answer(("r1", True, 0.9, None))])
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


async def test_one_near_threshold_record_calls_the_review_model_once_without_the_first_decision():
    ctx = Ctx(
        [answer(("r1", True, 0.95, None), ("r2", True, 0.55, None))],
        [answer(("r2", True, 0.8, None))],
    )
    ws = workspace(ctx, [record("r1"), record("r2")])
    await run(ctx, ws)
    review = ctx.llms["review"]
    assert review.calls == 1
    assert [r["record_id"] for r in review.tasks[0]["records"]] == ["r2"]
    assert "earlier_decisions" not in review.tasks[0]["records"][0]
    s1, s2 = ws.get("screening")
    assert not s1["near_threshold"] and len(s1["decisions"]) == 1
    assert s2["near_threshold"] and [d["screener"] for d in s2["decisions"]] == ["first", "second"]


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


async def test_agreement_in_the_band_adds_no_third_decision():
    ctx = Ctx([answer(("r1", True, 0.45, None))], [answer(("r1", True, 0.7, None))])
    ws = workspace(ctx, [record("r1")])
    await run(ctx, ws)
    assert ctx.llms["review"].calls == 1
    assert len(ws.get("screening")[0]["decisions"]) == 2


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
        ]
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


async def test_the_tool_refuses_a_missing_or_unlocked_protocol():
    ctx = Ctx([])
    ws = Workspace(ctx)
    ws.put("records", [record("r1")], Actor.code)
    assert "no protocol" in (await run(ctx, ws))["error"]
    ws.put("protocol", protocol(locked=False), Actor.code)
    assert "not locked" in (await run(ctx, ws))["error"]
    assert ctx.llm_calls == 0


async def test_the_tool_refuses_an_unknown_id_and_an_already_screened_record():
    ctx = Ctx([answer(("r1", True, 0.9, None))])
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


def checked(records: list[dict], screenings: list[dict] | None, kappa: Any = "absent") -> Any:
    ctx = Ctx([])
    ws = Workspace(ctx)
    ws.put("records", records, Actor.code)
    if screenings is not None:
        ws.put("screening", screenings, Actor.code)
    if kappa != "absent":
        ws.put("kappa", kappa, Actor.code)
    return check_screening(ws)


def test_the_check_is_green_for_a_complete_screening():
    s = screening("r1", [decision("r1", True)])
    assert checked([record("r1")], [s], None).ok


def test_the_check_is_red_when_a_record_has_no_screening():
    result = checked([record("r1"), record("r2")], [screening("r1", [decision("r1", True)])], None)
    assert not result.ok and "r2" in result.reason


def test_the_check_is_red_for_an_exclusion_without_a_reason():
    s = screening("r1", [decision("r1", False, reason="wrong_design")], include=False)
    result = checked([record("r1")], [s], None)
    assert not result.ok and "no reason" in result.reason and "r1" in result.reason


def test_the_check_is_red_for_a_near_threshold_record_with_one_decision():
    s = screening("r1", [decision("r1", True, 0.5)], near=True)
    result = checked([record("r1")], [s], None)
    assert not result.ok and "second decision" in result.reason


def test_the_check_is_red_when_kappa_was_never_written():
    s = screening("r1", [decision("r1", True)])
    result = checked([record("r1")], [s])
    assert not result.ok and "kappa" in result.reason


def test_the_check_is_red_when_kappa_is_empty_but_two_records_have_two_decisions():
    both = [decision("r1", True, 0.5), decision("r1", True, 0.5, screener="second")]
    other = [
        decision("r2", False, 0.5, "wrong_design"),
        decision("r2", True, 0.5, screener="second"),
    ]
    screenings = [
        screening("r1", both, near=True),
        screening("r2", other, near=True, include=True),
    ]
    result = checked([record("r1"), record("r2")], screenings, None)
    assert not result.ok and "kappa" in result.reason
    assert checked([record("r1"), record("r2")], screenings, 0.0).ok


async def test_new_search_strings_keep_the_screening_and_only_new_records_are_screened():
    ctx = Ctx(
        [
            answer(("r1", True, 0.95, None)),
            answer(("r2", False, 0.05, "wrong_design")),
        ]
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


def test_the_sample_is_fixed_by_record_id_and_its_share() -> None:
    ids = [f"p-{n}" for n in range(1000)]
    picked = [i for i in ids if sampled(i, 0.2)]
    assert 150 < len(picked) < 250
    assert picked == [i for i in ids if sampled(i, 0.2)]
    assert not any(sampled(i, 0.0) for i in ids) and all(sampled(i, 1.0) for i in ids)


async def test_a_sampled_record_gets_a_second_screener_even_when_the_first_is_sure():
    ctx = Ctx(
        [answer(("r1", True, 0.95, None), ("r2", False, 0.05, "wrong_design"))],
        [answer(("r1", True, 0.9, None), ("r2", False, 0.1, "wrong_design"))],
        screening_sample=1.0,
    )
    ws = workspace(ctx, [record("r1"), record("r2")])
    got = await run(ctx, ws)
    assert got["near_threshold"] == 0 and got["kappa"] == 1.0
    stored = ws.get("screening")
    assert [len(s["decisions"]) for s in stored] == [2, 2]
    assert not any(s["near_threshold"] for s in stored)
    assert check_screening(ws).ok


# -- low agreement --------------------------------------------------------------------------------


def _low_agreement_ctx(**settings: Any) -> Ctx:
    # r1 and r2 are sampled for the second screener and disagree, so kappa is negative. r3 and r4
    # are sure to the first screener and were not sampled.
    first = answer(
        ("r1", True, 0.9, None),
        ("r2", False, 0.1, "wrong_design"),
        ("r3", True, 0.95, None),
        ("r4", False, 0.05, "wrong_design"),
    )
    return Ctx(
        [first],
        [
            answer(("r1", False, 0.1, "wrong_design"), ("r2", True, 0.9, None)),
            answer(("r3", True, 0.9, None), ("r4", False, 0.1, "wrong_design")),
            answer(("r1", True, 0.9, None)),
            answer(("r2", False, 0.1, "wrong_design")),
        ],
        screening_band=0.0,
        **settings,
    )


def _sample_only(monkeypatch: pytest.MonkeyPatch, ids: set[str]) -> None:
    monkeypatch.setattr(
        "logos_hypothesis.evidence.screening.sampled", lambda record_id, share: record_id in ids
    )


async def test_kappa_below_the_target_has_the_second_screener_decide_every_record(monkeypatch):
    _sample_only(monkeypatch, {"r1", "r2"})
    ctx = _low_agreement_ctx(screening_kappa_target=0.8)
    ws = workspace(ctx, [record(f"r{i}") for i in range(1, 5)])
    got = await run(ctx, ws)
    stored = {s["record_id"]: s for s in ws.get("screening")}
    assert got["dual_screened_all"] is True and got["kappa_target"] == 0.8
    assert [d["screener"] for d in stored["r3"]["decisions"]] == ["first", "second"]
    assert [d["screener"] for d in stored["r4"]["decisions"]] == ["first", "second"]


async def test_kappa_at_the_target_leaves_the_other_records_to_one_screener(monkeypatch):
    _sample_only(monkeypatch, {"r1", "r2"})
    ctx = _low_agreement_ctx(screening_kappa_target=-1.0)
    ws = workspace(ctx, [record(f"r{i}") for i in range(1, 5)])
    got = await run(ctx, ws)
    stored = {s["record_id"]: s for s in ws.get("screening")}
    assert got["dual_screened_all"] is False
    assert len(stored["r3"]["decisions"]) == 1 and len(stored["r4"]["decisions"]) == 1


async def test_kappa_still_below_the_target_after_dual_screening_is_a_red_check_for_a_gap(
    monkeypatch,
):
    _sample_only(monkeypatch, {"r1", "r2"})
    ctx = _low_agreement_ctx(screening_kappa_target=0.8)
    ws = workspace(ctx, [record(f"r{i}") for i in range(1, 5)])
    await run(ctx, ws)
    assert ws.get("kappa") < 0.8
    got = check_screening(ws)
    assert got.ok is False
    assert "below the target 0.80" in got.reason and "cannot_repair" in got.reason
    assert "decided every record" not in got.reason


async def test_kappa_at_or_above_the_target_keeps_the_check_green():
    ctx = Ctx(
        [answer(("r1", True, 0.95, None), ("r2", False, 0.05, "wrong_design"))],
        [answer(("r1", True, 0.9, None), ("r2", False, 0.1, "wrong_design"))],
        screening_sample=1.0,
    )
    ws = workspace(ctx, [record("r1"), record("r2")])
    got = await run(ctx, ws)
    assert got["dual_screened_all"] is False
    assert check_screening(ws).ok
