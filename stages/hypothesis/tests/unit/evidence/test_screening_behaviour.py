from __future__ import annotations

import threading
from typing import Any

import pytest
from logos_engine import UsageMeter
from logos_engine.agent import Reply
from logos_engine.budget import TokenBudget
from logos_engine.harness import Actor, Workspace, bound_workspace
from logos_engine.harness.clock import repair_limit
from logos_engine.host import claim
from logos_engine.testing import tool_reply

from logos_hypothesis.evidence.models import (
    Concept,
    ExclusionReason,
    NotScreenedReason,
    Peco,
    Protocol,
    Record,
    Screening,
    ScreeningDecision,
)
from logos_hypothesis.evidence.screening import (
    ScreenArgs,
    _Answer,
    _criteria,
    _Decision,
    _leave_out,
    _problems,
    _screen,
    _task,
    agreement_restrictions,
    backlog_hint,
    check_screening,
    cohen_kappa,
    limit_line,
    not_screened_gaps,
    round_robin,
    round_room,
    screening_pending,
    unscreened_lines,
    valid_versions,
)
from logos_hypothesis.literature.models import Paper, SearchReport
from logos_hypothesis.settings import HypothesisSettings


class _Host:
    def write(self, name: str, value: Any) -> None:
        pass


class _Model:
    max_tokens = 1

    def __init__(self, replies: list[Reply]):
        self.replies = replies
        self.calls = 0

    def complete(self, messages, tools, **kwargs):
        del tools, kwargs
        self.calls += 1
        return self.replies[min(self.calls - 1, len(self.replies) - 1)]


class _Ctx:
    engine_key = "hypothesis"
    language = "en"

    def __init__(self, replies: list[Reply], **settings: Any):
        self.llm = _Model(replies)
        self.settings = HypothesisSettings(**settings)
        self.budget = TokenBudget(1_000_000, name="stage")
        self.usage = UsageMeter(budget=self.budget)
        self.events: list[tuple[str, dict[str, Any]]] = []
        self._keys: dict[str, int] = {}
        self._lock = threading.Lock()

    def llm_tools(self, role: str) -> _Model:
        return self.llm

    def claim_key(self, key: str) -> str:
        return claim(self._keys, self._lock, key)

    def agent_logs(self) -> None:
        return None

    def checkpoint(self) -> None:
        return None

    def write(self, name: str, value: Any) -> None:
        del name, value

    def emit(self, kind: str, payload: dict[str, Any], **_: Any) -> None:
        self.events.append((kind, payload))


class _Literature:
    def __init__(self, report: SearchReport):
        self.report = report
        self.looked_up: list[list[str]] = []

    async def lookup(self, dois: list[str]) -> SearchReport:
        self.looked_up.append(dois)
        return self.report


def _reply(*decisions: dict[str, Any]) -> Reply:
    return tool_reply(("finish", {"decisions": list(decisions)}))


def _workspace(ctx: _Ctx, records: list[Record], *, protocol: Protocol | None = None) -> Workspace:
    ws = Workspace(ctx)  # type: ignore[arg-type]
    ws.put("protocol", (protocol or _protocol()).model_dump(mode="json"), Actor.code)
    ws.put("records", [record.model_dump(mode="json") for record in records], Actor.code)
    return ws


def _protocol(version: int = 1, *, locked: bool = True, year_min: int = 2010) -> Protocol:
    return Protocol(
        version=version,
        question="Does setting relate to satisfaction?",
        peco=Peco(
            kind_of_person="developers",
            exposure="setting",
            comparator="office",
            outcome="satisfaction",
            stratum="Portugal",
        ),
        exposures=[Concept(key="setting", label="Work setting", columns=["Remote"])],
        outcomes=[Concept(key="satisfaction", label="Satisfaction", columns=["JobSat"])],
        inclusion=["empirical"],
        exclusion=["editorial"],
        sources=["openalex"],
        search_strings=["remote satisfaction"],
        year_min=year_min,
        locked=locked,
    )


def _record(record_id: str, round_number: int = 1, abstract: str = "abstract") -> Record:
    return Record(
        record_id=record_id,
        title=f"Title {record_id}",
        abstract=abstract,
        doi=f"10.1000/{record_id}",
        found_in_round=round_number,
    )


def _screening(
    record_id: str,
    decisions: list[ScreeningDecision],
    *,
    include: bool = True,
    reason: ExclusionReason | None = None,
    title_only: bool = False,
    protocol_version: int = 1,
) -> dict[str, Any]:
    return Screening(
        record_id=record_id,
        title=f"Title {record_id}",
        protocol_version=protocol_version,
        decisions=decisions,
        title_only=title_only,
        include=include,
        reason=reason,
    ).model_dump(mode="json")


def _decision(record_id: str, screener: str, include: bool, reason=None):
    return ScreeningDecision(
        record_id=record_id,
        screener=screener,
        include=include,
        score=0.8,
        reason=reason,
    )


def test_kappa_is_undefined_for_too_few_pairs_or_perfect_chance_agreement():
    assert cohen_kappa([]) is None
    assert cohen_kappa([(True, True), (True, True)]) is None


def test_screening_answer_problems_name_missing_extra_repeated_and_invalid_decisions():
    answer = _Answer(
        decisions=[
            _Decision(
                record_id="r1",
                include=True,
                score=0.9,
                reason="wrong_design",
                purpose="It bears on the named cell.",
            ),
            _Decision(record_id="r2", include=False, score=0.2),
            _Decision(record_id="r2", include=False, score=0.2, reason="not_empirical"),
            _Decision(record_id="r3", include=False, score=0.2, reason="not_a_reason"),
            _Decision(
                record_id="r4", include=True, score=0.8, purpose="It bears on the named cell."
            ),
        ]
    )
    problems = _problems(answer, ["r1", "r2", "r5"], ["setting x satisfaction"])
    assert problems == [
        "no decision for record(s): r5",
        "decision for record(s) that were not shown: r3, r4",
        "more than one decision for record(s): r2",
        "record r1 is included, so its reason must be null",
        "record r2 is excluded, so it needs a reason",
        "record r3: reason 'not_a_reason' is not one of wrong_population, wrong_exposure, "
        "wrong_outcome, wrong_design, not_empirical, out_of_date_range, language",
    ]


def test_screening_task_frames_records_and_preserves_stratum_and_previous_decisions():
    task = _task(
        _protocol(),
        [_record("r1")],
        "nonce",
        {"r1": [{"include": True, "score": 0.8, "reason": None}]},
    )
    assert task["question"] == "Does setting relate to satisfaction?"
    assert task["peco"] == {
        "kind_of_person": "developers",
        "exposure": "setting",
        "comparator": "office",
        "outcome": "satisfaction",
    }
    assert task["stratum_comment"] == "Portugal"
    assert task["records"][0]["title"] != "Title r1"
    assert task["records"][0]["earlier_decisions"][0]["include"] is True


def test_round_robin_prioritises_each_query_then_keeps_unranked_records():
    ranks = {"q1": ["r2", "r1", "r2"], "q2": ["r3", "r1"]}
    assert round_robin(ranks, ["r1", "r2", "r3", "r4"]) == ["r2", "r3", "r1", "r4"]


def test_round_room_reserves_each_round_cap_and_ignores_left_out_records():
    records = [_record("r1"), _record("r2"), _record("r3", 2), _record("r4", 2)]
    screened = [
        Screening(
            record_id="r1",
            decisions=[_decision("r1", "first", True)],
            include=True,
        )
    ]
    rooms = round_room(
        records,
        screened,
        {"r4"},
        {"q": ["r2", "r1", "r3", "r4"]},
        cap=2,
    )
    assert rooms == {1: (["r2"], []), 2: (["r3"], [])}


def test_leaving_records_out_is_idempotent_for_an_empty_batch_and_records_reason():
    ws = Workspace(_Host())  # type: ignore[arg-type]
    _leave_out(ws, [], NotScreenedReason.round_cap)
    assert ws.get("not_screened") is None
    _leave_out(ws, ["r1", "r2"], NotScreenedReason.budget)
    assert ws.get("not_screened") == [
        {"record_id": "r1", "reason": "budget"},
        {"record_id": "r2", "reason": "budget"},
    ]


def test_screening_limits_and_backlog_hint_are_concrete():
    assert limit_line("unscreened_round_cap", n=2) == "2 records were not screened (round cap)"
    assert unscreened_lines(
        [NotScreenedReason.round_cap, NotScreenedReason.budget, NotScreenedReason.budget]
    ) == [
        "1 records were not screened (round cap)",
        "2 records were not screened (token budget)",
    ]
    assert "backlog true" in backlog_hint(3, 10)


def test_valid_versions_keeps_versions_with_the_same_eligibility_criteria():
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ws.put("protocol", _protocol(1).model_dump(mode="json"), Actor.code)
    ws.put("protocol", _protocol(2).model_dump(mode="json"), Actor.code)
    ws.put("protocol", _protocol(3, year_min=2012).model_dump(mode="json"), Actor.code)
    assert valid_versions(ws, _protocol(2)) == {1, 2}
    assert _criteria(_protocol(1)) != _criteria(_protocol(3, year_min=2012))


def test_screening_pending_is_false_without_a_locked_protocol_and_true_for_uncovered_records():
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ws.put("protocol", _protocol(locked=False).model_dump(mode="json"), Actor.code)
    ws.put("records", [_record("r1").model_dump(mode="json")], Actor.code)
    assert screening_pending(ws) is False
    ws.put("protocol", _protocol().model_dump(mode="json"), Actor.code)
    assert screening_pending(ws) is True
    ws.put(
        "screening",
        [_screening("r1", [_decision("r1", "first", True)])],
        Actor.agent,
    )
    assert screening_pending(ws) is False


def test_check_screening_reports_missing_unlocked_old_and_unreasoned_records():
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ws.put("records", [_record("r1").model_dump(mode="json")], Actor.code)
    assert not check_screening(ws).ok and "no screening" in check_screening(ws).reason
    ws.put("protocol", _protocol(locked=False).model_dump(mode="json"), Actor.code)
    ws.put("screening", [_screening("r1", [_decision("r1", "first", True)])], Actor.agent)
    assert not check_screening(ws).ok and "amended" in check_screening(ws).reason
    ws.put("protocol", _protocol(2, year_min=2012).model_dump(mode="json"), Actor.code)
    assert not check_screening(ws).ok and "older eligibility" in check_screening(ws).reason
    ws.put(
        "screening",
        [
            _screening(
                "r1",
                [_decision("r1", "first", False)],
                include=False,
                protocol_version=2,
            )
        ],
        Actor.agent,
    )
    assert not check_screening(ws).ok and "no reason" in check_screening(ws).reason


def test_check_screening_requires_dual_decisions_and_a_recorded_kappa():
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ws.put("protocol", _protocol().model_dump(mode="json"), Actor.code)
    ws.put("records", [_record("r1").model_dump(mode="json")], Actor.code)
    ws.put(
        "screening",
        [_screening("r1", [_decision("r1", "first", True)])],
        Actor.agent,
    )
    ws.put("screening_dual_limit", 2, Actor.code)
    ws.put("screening_screeners", 2, Actor.code)
    assert "needs two screeners" in check_screening(ws).reason
    ws.put(
        "screening",
        [
            _screening(
                "r1",
                [_decision("r1", "first", True), _decision("r1", "second", False)],
                include=False,
                reason=ExclusionReason.wrong_design,
            )
        ],
        Actor.agent,
    )
    assert "kappa" in check_screening(ws).reason
    ws.put("kappa", 0.0, Actor.agent)
    assert check_screening(ws).ok


def test_agreement_restrictions_describe_disagreement_title_only_and_left_out_records():
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ws.put(
        "records",
        [
            _record("r1").model_dump(mode="json"),
            _record("r2").model_dump(mode="json"),
            _record("r3").model_dump(mode="json"),
        ],
        Actor.code,
    )
    ws.put(
        "screening",
        [
            _screening(
                "r1",
                [_decision("r1", "first", True), _decision("r1", "second", False)],
                include=False,
                reason=ExclusionReason.wrong_design,
            ),
            _screening(
                "r2",
                [_decision("r2", "first", True)],
                title_only=True,
            ),
            _screening(
                "r3",
                [_decision("r3", "first", False), _decision("r3", "second", False)],
                include=False,
                reason=ExclusionReason.wrong_design,
            ),
        ],
        Actor.agent,
    )
    ws.put("screening_kappa_target", 0.8, Actor.code)
    _leave_out(ws, ["r4"], NotScreenedReason.round_cap)
    ws.put("max_screened_per_round", 2, Actor.code)
    lines = agreement_restrictions(ws)
    assert "Cohen's kappa" in lines[0] and "below the target" in lines[0]
    assert "read on their title alone" in lines[1]
    assert "Not screened: 1" in lines[2]
    assert not_screened_gaps(ws) == [lines[2]]


@pytest.mark.asyncio
async def test_screening_fills_a_lookup_abstract_and_keeps_retracted_and_title_only_records():
    ctx = _Ctx(
        [
            _reply(
                {
                    "record_id": "r2",
                    "include": True,
                    "score": 0.9,
                    "reason": None,
                    "purpose": "It bears on the named cell.",
                }
            ),
            _reply(
                {
                    "record_id": "r3",
                    "include": False,
                    "score": 0.3,
                    "reason": "wrong_design",
                }
            ),
        ],
        review_depth="brief",
        screening_batch=10,
    )
    records = [
        _record("r1"),
        _record(
            "r2",
            abstract="",
        ),
        _record("r3", abstract=""),
    ]
    records[0] = records[0].model_copy(update={"is_retracted": True})
    records[1] = records[1].model_copy(update={"doi": "10.1000/missing-abstract"})
    records[2] = records[2].model_copy(update={"doi": ""})
    literature = _Literature(
        SearchReport(
            papers=[
                Paper(
                    paper_id="p2",
                    title="Recovered title",
                    doi="10.1000/missing-abstract",
                    abstract="Recovered abstract",
                    year=2020,
                )
            ]
        )
    )
    ws = _workspace(ctx, records)
    with bound_workspace(ws):
        result = await _screen(ctx, ScreenArgs(), lambda _: literature)
    assert result == {
        "screened": 3,
        "included": 1,
        "excluded": 2,
        "abstracts_found_by_doi": 1,
        "title_only": 1,
        "third_screener": 0,
        "kappa": None,
        "kappa_target": 0.8,
        "dual_screened_all": False,
        "not_screened_beyond_round_cap": 0,
    }
    assert literature.looked_up == [["10.1000/missing-abstract"]]
    stored = {s["record_id"]: s for s in ws.get("screening")}
    assert stored["r1"]["reason"] == "retracted"
    assert stored["r2"]["include"] is True
    assert stored["r3"]["title_only"] is True
    assert stored["r3"]["reason"] == "wrong_design"
    assert ws.get("records")[1]["abstract"] == "Recovered abstract"


@pytest.mark.asyncio
async def test_systematic_screening_escalates_disagreement_to_a_third_screener():
    ctx = _Ctx(
        [
            _reply(
                {
                    "record_id": "r1",
                    "include": True,
                    "score": 0.8,
                    "reason": None,
                    "purpose": "It bears on the named cell.",
                },
                {
                    "record_id": "r2",
                    "include": False,
                    "score": 0.8,
                    "reason": "wrong_design",
                },
            ),
            _reply(
                {"record_id": "r1", "include": False, "score": 0.6, "reason": "wrong_design"},
                {"record_id": "r2", "include": False, "score": 0.8, "reason": "wrong_design"},
            ),
            _reply(
                {
                    "record_id": "r1",
                    "include": True,
                    "score": 0.9,
                    "reason": None,
                    "purpose": "It bears on the named cell.",
                }
            ),
        ],
        review_depth="systematic",
        screening_dual_limit=10,
        screening_batch=10,
    )
    ws = _workspace(ctx, [_record("r1"), _record("r2")])
    with bound_workspace(ws):
        result = await _screen(ctx, ScreenArgs(), lambda _: _Literature(SearchReport()))
    assert result["screened"] == 2
    assert result["third_screener"] == 1
    assert result["dual_screened_all"] is True
    assert result["kappa"] == 0.0
    r1 = next(s for s in ws.get("screening") if s["record_id"] == "r1")
    assert [d["screener"] for d in r1["decisions"]] == ["first", "second", "third"]
    assert r1["include"] is True


@pytest.mark.asyncio
async def test_screening_round_cap_then_backlog_keeps_the_first_batch_and_reads_the_rest():
    ctx = _Ctx(
        [
            _reply(
                {
                    "record_id": "r1",
                    "include": True,
                    "score": 0.9,
                    "reason": None,
                    "purpose": "It bears on the named cell.",
                }
            ),
            _reply(
                {
                    "record_id": "r2",
                    "include": True,
                    "score": 0.9,
                    "reason": None,
                    "purpose": "It bears on the named cell.",
                }
            ),
        ],
        review_depth="brief",
        max_screened_per_round=1,
        screening_batch=10,
    )
    ws = _workspace(ctx, [_record("r1"), _record("r2")])
    ws.put("search_ranks", {"q": ["r1", "r2"]}, Actor.code)
    with bound_workspace(ws):
        first = await _screen(ctx, ScreenArgs(), lambda _: _Literature(SearchReport()))
        second = await _screen(ctx, ScreenArgs(backlog=True), lambda _: _Literature(SearchReport()))
    assert first["screened"] == 1 and first["not_screened_beyond_round_cap"] == 1
    assert second["screened"] == 1 and second["not_screened_beyond_round_cap"] == 0
    assert ws.get("not_screened") == []
    assert {s["record_id"] for s in ws.get("screening")} == {"r1", "r2"}


@pytest.mark.asyncio
async def test_screening_stops_before_a_batch_when_the_repair_budget_is_spent():
    ctx = _Ctx([], review_depth="brief")
    ctx.budget = TokenBudget(10, name="stage", used=6)
    ws = _workspace(ctx, [_record("r1"), _record("r2")])
    limit_token = repair_limit.set(lambda _within_share: "the test budget is spent")
    try:
        with bound_workspace(ws):
            result = await _screen(ctx, ScreenArgs(), lambda _: _Literature(SearchReport()))
    finally:
        repair_limit.reset(limit_token)
    assert result["screened"] == 0
    assert "screening stopped" in result["stopped"]
    assert {n["record_id"] for n in ws.get("not_screened")} == {"r1", "r2"}


@pytest.mark.asyncio
async def test_screening_rejects_unknown_already_screened_and_left_out_explicit_records():
    ctx = _Ctx([], review_depth="brief")
    ws = _workspace(ctx, [_record("r1")])
    with bound_workspace(ws):
        unknown = await _screen(
            ctx, ScreenArgs(record_ids=["r9"]), lambda _: _Literature(SearchReport())
        )
    assert "Unknown record" in unknown["error"]
    ws.put(
        "screening",
        [_screening("r1", [_decision("r1", "first", True)])],
        Actor.agent,
    )
    with bound_workspace(ws):
        already = await _screen(
            ctx, ScreenArgs(record_ids=["r1"]), lambda _: _Literature(SearchReport())
        )
    assert "already screened" in already["error"]
    ws.put("screening", [], Actor.agent)
    _leave_out(ws, ["r1"], NotScreenedReason.round_cap)
    with bound_workspace(ws):
        left = await _screen(
            ctx, ScreenArgs(record_ids=["r1"]), lambda _: _Literature(SearchReport())
        )
    assert "left out of the screening" in left["error"]


def _kept(record_id: str, score: float) -> dict[str, Any]:
    return {
        "record_id": record_id,
        "include": True,
        "score": score,
        "reason": None,
        "purpose": "It bears on the named cell.",
    }


@pytest.mark.asyncio
async def test_a_decision_made_while_the_search_ran_is_reused_and_the_round_selects_the_same():
    from logos_hypothesis.evidence.prescreen import Prescreen
    from logos_hypothesis.evidence.search import _new_records, query_ranks

    papers = [
        Paper(paper_id=f"p{n}", title=f"Paper {n}", doi=f"10.1000/p{n}", abstract=f"text {n}")
        for n in range(1, 6)
    ]
    records = _new_records(papers, [], 1)
    ids = [r.record_id for r in records]
    settings = {"review_depth": "brief", "max_screened_per_round": 3, "screening_batch": 10}

    async def whole_round(ctx: _Ctx, ws: Workspace) -> list[str]:
        ws.put("records", [r.model_dump(mode="json") for r in records], Actor.code)
        ranks = query_ranks(
            SearchReport(ranked={"q": {"openalex": papers}}), [r.model_dump() for r in records]
        )
        ws.put("search_ranks", ranks, Actor.code)
        with bound_workspace(ws):
            await _screen(ctx, ScreenArgs(), lambda _: _Literature(SearchReport()))
        return [s["record_id"] for s in ws.get("screening")]

    # the reference: the round screens the first three places of the ranks, all in one call
    ref = _Ctx([_reply(*(_kept(i, 0.5) for i in ids[:3]))], **settings)
    chosen = await whole_round(ref, _workspace(ref, []))
    assert chosen == ids[:3] and ref.llm.calls == 1

    # a source answered with two papers before the round ended: they are read then; the round,
    # which holds the whole ranking, selects the same three and asks only for the third
    ctx = _Ctx([_reply(*(_kept(i, 0.91) for i in ids[:2])), _reply(_kept(ids[2], 0.5))], **settings)
    ws = _workspace(ctx, [])
    early = Prescreen(ctx, ws, 1)  # type: ignore[arg-type]
    with bound_workspace(ws):
        early.add("openalex", {"q": papers[:2]})
        await early.finish()
    assert ctx.llm.calls == 1 and len(ws.get("screen_cache")) == 2
    assert await whole_round(ctx, ws) == chosen
    assert ctx.llm.calls == 2
    scores = {s["record_id"]: s["decisions"][0]["score"] for s in ws.get("screening")}
    assert scores == {ids[0]: 0.91, ids[1]: 0.91, ids[2]: 0.5}

    # positive control: a record whose words changed since it was read early is read again
    ctx = _Ctx(
        [
            _reply(*(_kept(i, 0.91) for i in ids[:2])),
            _reply(_kept(ids[0], 0.2), _kept(ids[2], 0.5)),
        ],
        **settings,
    )
    ws = _workspace(ctx, [])
    early = Prescreen(ctx, ws, 1)  # type: ignore[arg-type]
    with bound_workspace(ws):
        early.add("openalex", {"q": papers[:2]})
        await early.finish()
    records[0] = records[0].model_copy(update={"abstract": "another source's words"})
    assert await whole_round(ctx, ws) == chosen
    scores = {s["record_id"]: s["decisions"][0]["score"] for s in ws.get("screening")}
    assert scores == {ids[0]: 0.2, ids[1]: 0.91, ids[2]: 0.5}
