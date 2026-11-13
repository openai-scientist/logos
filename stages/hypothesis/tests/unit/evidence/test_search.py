import asyncio
from typing import Any

import pytest
from logos_contract.actions import PermissionPolicy, Presence, Preset
from logos_engine.budget import TokenBudget
from logos_engine.harness import (
    ActionPipeline,
    Actor,
    ContractItem,
    HarnessSpec,
    InboxKind,
    ItemState,
    Workspace,
    bound_workspace,
    work,
)
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.testing import ProbeCtx, tool_reply

from logos_hypothesis.engine import CONTRACT, OUTCOMES, build_spec
from logos_hypothesis.evidence.models import ExclusionReason, Prisma
from logos_hypothesis.evidence.search import (
    SEARCH_PROGRESS,
    build_prisma,
    check_prisma,
    check_search_log,
    check_stopping,
    failed_sources,
    refuse_early_give_up,
    search_limit,
    search_tools,
    unsent_sources,
)
from logos_hypothesis.literature.models import Paper, SearchReport, SourceStats
from logos_hypothesis.settings import HypothesisSettings

PROTOCOL = {
    "version": 1,
    "locked": True,
    "year_min": 2010,
    "search_strings": ["q one", "q two"],
    "sources": ["openalex"],
}


class Ctx:
    def __init__(self, spent: int = 0, progress_seconds: float = 20.0) -> None:
        self.settings = HypothesisSettings(
            literature_max_results_per_query=7, progress_seconds=progress_seconds
        )
        self.writes: dict[str, Any] = {}
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.budget = TokenBudget(1000, name="stage", used=spent)

    def write(self, name: str, value: Any) -> None:
        self.writes[name] = value

    def emit(self, kind: str, payload: dict[str, Any], **_: Any) -> None:
        self.events.append((kind, payload))


class FakeLiterature:
    def __init__(self, reports: list[SearchReport]):
        self.reports = reports
        self.calls: list[dict[str, Any]] = []

    async def search(
        self, queries: list[str], *, limit: int, year_min: int = 0, sources: Any = None
    ) -> SearchReport:
        self.calls.append(
            {"queries": queries, "limit": limit, "year_min": year_min, "sources": sources}
        )
        return self.reports[len(self.calls) - 1]


def _paper(title: str, doi: str = "") -> Paper:
    return Paper(paper_id="", title=title, doi=doi, abstract="abstract", year=2020)


def _setup(
    reports: list[SearchReport],
    protocol: dict[str, Any] | None = PROTOCOL,
    spent: int = 0,
    ctx: Ctx | None = None,
    literature: FakeLiterature | None = None,
):
    ctx = ctx or Ctx(spent)
    ws = Workspace(ctx)  # type: ignore[arg-type]
    if protocol is not None:
        ws.put("protocol", protocol, Actor.agent)
    literature = literature or FakeLiterature(reports)
    tool = search_tools(lambda _ctx: literature)[0].tool

    def call(**args: Any) -> dict[str, Any]:
        with bound_workspace(ws):
            return asyncio.run(tool.run(ctx, tool.args(**args)))

    return ws, literature, call


class SlowLiterature(FakeLiterature):
    async def search(self, queries: list[str], **kwargs: Any) -> SearchReport:
        await asyncio.sleep(0.3)  # the sources answer slowly
        return await super().search(queries, **kwargs)


def test_a_slow_search_round_still_reports_that_it_goes_on() -> None:
    report = SearchReport(papers=[_paper("Alpha study")], per_query={"q one": {"openalex": 1}})
    fast = Ctx()
    _, _, call = _setup([report], ctx=fast)
    call(queries=["q one"])
    # positive control: a quick round reports its start once
    assert [k for k, _ in fast.events] == [SEARCH_PROGRESS]
    slow = Ctx(progress_seconds=0.05)
    _, _, call = _setup([report], ctx=slow, literature=SlowLiterature([report]))
    assert call(queries=["q one"])["new_records"] == 1
    beats = [p for kind, p in slow.events if kind == SEARCH_PROGRESS]
    assert len(beats) >= 3 and all(
        p == {"round": 1, "queries": 1, "sources": ["openalex"]} for p in beats
    )
    assert SEARCH_PROGRESS in build_spec().activity_types


def test_two_rounds_dedup_across_rounds_and_count_prisma() -> None:
    round_one = SearchReport(
        papers=[_paper("Alpha study", "10.1/a"), _paper("Beta study")],
        per_query={"q one": {"openalex": 2, "arxiv": 1}},
    )
    round_two = SearchReport(
        papers=[
            _paper("Alpha study again", "https://doi.org/10.1/A"),  # same DOI as round one
            _paper("BETA  study!"),  # same title as round one
            _paper("Gamma study"),
        ],
        per_query={"q two": {"openalex": 3}},
    )
    ws, literature, call = _setup([round_one, round_two])

    first = call(queries=["q one"])
    assert first == {
        "round": 1,
        "hits": 3,
        "new_records": 2,
        "hits_by_source": {"openalex": 2, "arxiv": 1},
        "provider_errors": [],
    }
    second = call(queries=["q two"])
    assert second["round"] == 2
    assert second["new_records"] == 1

    assert literature.calls[0] == {
        "queries": ["q one"],
        "limit": 7,
        "year_min": 2010,
        "sources": {"q one": ["openalex"]},
    }
    log = ws.get("search_log")
    assert {e["limit"] for e in log} == {7}
    assert [(e["round"], e["query"], e["source"], e["hits"]) for e in log] == [
        (1, "q one", "openalex", 2),
        (1, "q one", "arxiv", 1),
        (2, "q two", "openalex", 3),
    ]
    records = ws.get("records")
    assert [(r["title"], r["found_in_round"]) for r in records] == [
        ("Alpha study", 1),
        ("Beta study", 1),
        ("Gamma study", 2),
    ]
    prisma = Prisma(**ws.get("prisma"))
    assert (prisma.identified, prisma.duplicates_removed, prisma.screened) == (6, 3, 0)
    assert prisma.identified_by_source == {"openalex": 5, "arxiv": 1}
    assert check_search_log(ws).ok


def test_provider_errors_are_reported() -> None:
    from logos_hypothesis.literature.models import SourceStats

    report = SearchReport(
        per_query={"q one": {"openalex": 0}},
        per_source={"arxiv": SourceStats(errors=["timeout"])},
    )
    _, _, call = _setup([report])
    assert call(queries=["q one"])["provider_errors"] == ["arxiv: timeout"]


def test_query_outside_the_protocol_is_refused_without_a_search() -> None:
    ws, literature, call = _setup([SearchReport()])
    assert "free text" in call(queries=["q one", "free text"])["error"]
    assert literature.calls == []
    assert ws.get("search_log") is None


def test_search_needs_a_locked_protocol() -> None:
    _, _, call = _setup([SearchReport()], protocol={**PROTOCOL, "locked": False})
    assert "lock" in call(queries=["q one"])["error"]
    _, _, call = _setup([SearchReport()], protocol=None)
    assert "lock" in call(queries=["q one"])["error"]


def test_search_log_is_red_before_any_round() -> None:
    ws, _, _ = _setup([])
    assert check_search_log(ws).ok is False


def _screen(record_id: str, include: bool, reason: ExclusionReason | None = None) -> dict:
    return {"record_id": record_id, "include": include, "reason": reason}


def test_build_prisma_counts_from_the_stored_objects() -> None:
    log = [
        {"round": 1, "query": "q", "source": "openalex", "hits": 4},
        {"round": 1, "query": "q", "source": "arxiv", "hits": 3},
    ]
    records = [{"record_id": f"r{i}"} for i in range(5)]
    screening = [
        _screen("r0", True),
        _screen("r1", False, ExclusionReason.wrong_design),
        _screen("r2", False, ExclusionReason.wrong_design),
        _screen("r3", False, ExclusionReason.language),
    ]
    prisma = build_prisma(log, records, screening)
    assert prisma.identified == 7
    assert prisma.identified_by_source == {"openalex": 4, "arxiv": 3}
    assert prisma.duplicates_removed == 2
    assert (prisma.screened, prisma.excluded, prisma.included) == (4, 3, 1)
    assert prisma.excluded_by_reason == {
        ExclusionReason.wrong_design: 2,
        ExclusionReason.language: 1,
    }
    assert check_prisma(prisma, 5) == []


def test_duplicates_removed_never_goes_below_zero() -> None:
    log = [{"round": 1, "query": "q", "source": "openalex", "hits": 1}]
    assert build_prisma(log, [{}, {}], []).duplicates_removed == 0


def _good() -> Prisma:
    return Prisma(
        identified=10,
        duplicates_removed=2,
        screened=8,
        excluded=5,
        included=3,
        excluded_by_reason={ExclusionReason.language: 5},
    )


@pytest.mark.parametrize(
    ("change", "record_count", "word"),
    [
        ({"identified": 11}, 8, "duplicates removed"),
        (
            {"screened": 9, "excluded": 6, "included": 3, "excluded_by_reason": {"language": 6}},
            8,
            "more than",
        ),
        ({"included": 2}, 8, "included"),
        ({"excluded_by_reason": {"language": 4}}, 8, "reasons"),
    ],
)
def test_check_prisma_catches_each_broken_sum(
    change: dict[str, Any], record_count: int, word: str
) -> None:
    assert check_prisma(_good(), 8) == []
    problems = check_prisma(_good().model_copy(update=change), record_count)
    assert len(problems) == 1
    assert word in problems[0]


def _stopping_ws(screening: list[dict[str, Any]], spent: int = 0) -> Workspace:
    ws = Workspace(Ctx(spent))  # type: ignore[arg-type]
    ws.put("search_log", [{"round": 1, "hits": 3}, {"round": 2, "hits": 3}], Actor.agent)
    ws.put(
        "records",
        [
            {"record_id": "a", "found_in_round": 1},
            {"record_id": "b", "found_in_round": 2},
            {"record_id": "c", "found_in_round": 2},
            {"record_id": "d", "found_in_round": 2},
        ],
        Actor.agent,
    )
    ws.put("screening", screening, Actor.agent)
    return ws


def test_stopping_is_red_while_the_last_round_is_unscreened() -> None:
    result = check_stopping(_stopping_ws([_screen("a", True), _screen("b", True)]), 2)
    assert not result.ok
    assert result.reason == "screen the records of round 2 first"


def test_stopping_is_red_when_the_last_round_added_k_eligible_papers() -> None:
    screening = [_screen(r, True) for r in "abcd"]
    result = check_stopping(_stopping_ws(screening), 2)
    assert not result.ok
    assert "added 3 eligible papers" in result.reason


def test_stopping_is_green_when_the_last_round_added_fewer_than_k() -> None:
    screening = [
        _screen("a", True),
        _screen("b", True),
        _screen("c", False, ExclusionReason.language),
        _screen("d", False, ExclusionReason.language),
    ]
    assert check_stopping(_stopping_ws(screening), 2).ok
    assert not check_stopping(_stopping_ws(screening), 1).ok


def test_stopping_is_red_while_no_record_is_eligible() -> None:
    screening = [_screen(r, False, ExclusionReason.wrong_population) for r in "abcd"]
    result = check_stopping(_stopping_ws(screening), 2)
    assert not result.ok and "no record is eligible yet" in result.reason


def test_stopping_is_red_before_any_round() -> None:
    assert not check_stopping(Workspace(Ctx()), 2).ok  # type: ignore[arg-type]


def test_stopping_is_red_below_the_floor_of_screened_records() -> None:
    screening = [
        _screen("a", True),
        _screen("b", True),
        _screen("c", False, ExclusionReason.language),
        _screen("d", False, ExclusionReason.language),
    ]
    result = check_stopping(_stopping_ws(screening), 2, min_screened=5)
    assert not result.ok and "4 records are screened" in result.reason
    assert check_stopping(_stopping_ws(screening), 2, min_screened=4).ok


def test_stopping_at_the_round_limit_names_the_gap_instead_of_asking_for_a_round() -> None:
    screening = [_screen(r, True) for r in "abcd"]
    result = check_stopping(_stopping_ws(screening), 2, max_rounds=2)
    assert not result.ok
    assert result.reason == (
        "the search is not saturated: the last round added 3 eligible papers; the search ran "
        "its limit of 2 rounds"
    )
    open_round = check_stopping(_stopping_ws(screening), 2, max_rounds=3).reason
    assert "(1 of 3 rounds left)" in open_round and "search string that has not run" in open_round


def _rounds_ws(log: list[dict[str, Any]], eligible_in_round_1: int) -> Workspace:
    """A log of the given entries and a first round of ``eligible_in_round_1`` eligible papers."""
    ws = Workspace(Ctx())  # type: ignore[arg-type]
    ws.put("search_log", log, Actor.agent)
    ids = [f"r{n}" for n in range(eligible_in_round_1)]
    ws.put("records", [{"record_id": i, "found_in_round": 1} for i in ids], Actor.agent)
    ws.put("screening", [_screen(i, True) for i in ids], Actor.agent)
    return ws


def _entry(round_number: int, error: str = "") -> dict[str, Any]:
    return {"round": round_number, "query": "q", "source": "openalex", "hits": 0, "error": error}


def test_a_last_round_that_every_source_refused_does_not_show_saturation() -> None:
    """The second round failed with HTTP 429 on every query, so it added no record: that is no
    sign that the search is complete."""
    ws = _rounds_ws([_entry(1), _entry(2, "'q': HTTP 429")], eligible_in_round_1=20)
    result = check_stopping(ws, 3, max_rounds=3)
    assert not result.ok and "only one round was answered" in result.reason
    answered_twice = _rounds_ws([_entry(1), _entry(2), _entry(3, "'q': HTTP 429")], 1)
    assert check_stopping(answered_twice, 3, max_rounds=4).ok  # a refused round changes nothing


def test_stopping_is_red_after_one_answered_round_and_green_after_two() -> None:
    one = _rounds_ws([_entry(1)], eligible_in_round_1=1)
    result = check_stopping(one, 3, max_rounds=5)
    assert not result.ok and "second round needs a search string that has not run" in result.reason
    capped = check_stopping(one, 3, max_rounds=1)
    assert not capped.ok and "limit of 1 rounds" in capped.reason
    two = _rounds_ws([_entry(1), _entry(2)], eligible_in_round_1=1)
    assert check_stopping(two, 3, max_rounds=5).ok


def test_stopping_is_red_when_no_round_was_answered() -> None:
    ws = _rounds_ws([_entry(1, "'q': HTTP 429")], eligible_in_round_1=0)
    result = check_stopping(ws, 3, max_rounds=3)
    assert not result.ok and "no source answered in any round" in result.reason


def test_a_give_up_on_the_stopping_rule_is_refused_while_a_round_is_free() -> None:
    ws = _rounds_ws([_entry(1), _entry(2, "'q': HTTP 429")], eligible_in_round_1=20)
    refusal = refuse_early_give_up(ws, 3)
    assert "1 of 3 search rounds are still free" in refusal and "another item" in refusal
    assert refuse_early_give_up(ws, 2) == ""
    assert refuse_early_give_up(Workspace(Ctx()), 3).startswith("3 of 3")  # type: ignore[arg-type]


def test_a_round_past_the_limit_is_refused_without_a_search() -> None:
    empty = SearchReport(papers=[], per_query={"q one": {"openalex": 0}})
    strings = [f"q {n}" for n in range(6)]
    ws, literature, call = _setup([empty] * 4, {**PROTOCOL, "search_strings": strings})
    limit = HypothesisSettings().max_search_rounds
    for n in range(limit):
        assert "error" not in call(queries=[strings[n]])
    refused = call(queries=[strings[limit]])
    assert f"limit of {limit} rounds" in refused["error"]
    assert len(literature.calls) == limit


def test_a_round_after_the_first_is_refused_once_the_stage_spent_its_search_share() -> None:
    """The stage spent 450 of 1000 tokens, over the 40 percent a search round may start at: round
    1 still runs, round 2 does not, and the same stage with 350 spent runs both."""
    empty = SearchReport(papers=[], per_query={"q one": {"openalex": 0}})
    strings = ["q one", "q two", "q three"]
    protocol = {**PROTOCOL, "search_strings": strings}
    ws, literature, call = _setup([empty] * 3, protocol, spent=450)
    assert "error" not in call(queries=["q one"])
    refused = call(queries=["q two"])
    assert "more than 40% of its tokens" in refused["error"]
    assert "gap of the review" in refused["error"]
    assert len(literature.calls) == 1
    _, literature, call = _setup([empty] * 3, protocol, spent=350)
    assert "error" not in call(queries=["q one"]) and "error" not in call(queries=["q two"])
    assert len(literature.calls) == 2


def test_stopping_names_the_token_share_as_the_gap_and_allows_the_give_up() -> None:
    """Three eligible papers in the last round ask for another round. A stage past its search
    share cannot run one: the rule names that limit and ``cannot_repair`` is no longer refused.
    Under the share the rule still asks for a round and refuses the give-up."""
    screening = [_screen(r, True) for r in "abcd"]
    spent = _stopping_ws(screening, spent=450)
    result = check_stopping(spent, 2, max_rounds=3, budget_share=0.4)
    assert result.reason == (
        "the search is not saturated: the last round added 3 eligible papers; the stage spent "
        "more than 40% of its tokens, so no round runs"
    )
    assert refuse_early_give_up(spent, 3, 0.4) == ""
    fresh = _stopping_ws(screening, spent=350)
    asks = check_stopping(fresh, 2, max_rounds=3, budget_share=0.4)
    assert "(1 of 3 rounds left)" in asks.reason
    assert refuse_early_give_up(fresh, 3, 0.4).startswith("1 of 3 search rounds are still free")


def _stopping_item() -> ContractItem:
    return next(item for item in CONTRACT if item.key == "stopping")


async def _repair_stopping(max_rounds: int, spent: int) -> tuple[Any, ActionPipeline, Journal]:
    """The stopping item of the stage, alone in a contract, after its repair: the last round of
    two added three eligible papers, so the rule asks for another round, and the agent says it
    cannot run one. The stage spent ``spent`` of its 100000 tokens."""
    ctx = ProbeCtx(
        "hypothesis",
        [tool_reply(("cannot_repair", {"item": "stopping", "reason": "no round can run"}))]
        + [tool_reply(("finish", {"note": "done"}))],
    )
    ctx.budget.charge(spent)
    ws = Workspace(ctx)  # type: ignore[arg-type]
    limits = {"saturation_k": 2, "min_screened": 0, "max_search_rounds": max_rounds}
    ws.put("limits", {**limits, "search_budget_share": 0.4}, Actor.code)
    ws.put("search_log", [{"round": 1, "hits": 3}, {"round": 2, "hits": 3}], Actor.agent)
    ws.put(
        "records",
        [{"record_id": r, "found_in_round": 1 if r == "a" else 2} for r in "abcd"],
        Actor.agent,
    )
    ws.put("screening", [_screen(r, True) for r in "abcd"], Actor.agent)
    spec = HarnessSpec(
        engine_key="hypothesis",
        version="1",
        contract=[_stopping_item()],
        prelude=[],
        tools=[],
        actions={},
        guards=[],
        reviewers=[],
        system_prompt="Repair the stopping rule.",
        handoff=("report.json", "hypothesis.report/v1"),
        build_handoff=lambda _ws: {},
        outcomes=OUTCOMES,
    )
    policy = PermissionPolicy(presets={"hypothesis": Preset.co_work}, presence=Presence.present)
    pipeline = ActionPipeline(ctx, ws, policy, "hypothesis", [], lambda: None)
    journal = Journal(ctx, HarnessState(), persist=False)  # type: ignore[arg-type]
    status = await work(ctx, spec, ws, pipeline, journal)  # type: ignore[arg-type]
    return status["stopping"], pipeline, journal


@pytest.mark.parametrize(
    ("max_rounds", "spent", "limit"),
    [
        (2, 0, "the search ran its limit of 2 rounds"),
        (3, 45_000, "the stage spent more than 40% of its tokens, so no round runs"),
    ],
)
async def test_a_stopping_rule_a_search_limit_keeps_unmet_ends_as_a_gap_with_no_question(
    max_rounds: int, spent: int, limit: str
) -> None:
    item, pipeline, journal = await _repair_stopping(max_rounds, spent)
    # no round can run, so no repair can meet the rule: it opens no task and the stage records it
    assert item.state is ItemState.not_applicable and limit in item.reason
    assert not [i for i in pipeline.inbox() if i.kind is InboxKind.needs_you]
    assert journal.state.attempts == {} and pipeline.entries() == []


async def test_a_stopping_rule_with_a_round_still_free_goes_to_the_researcher() -> None:
    item, pipeline, journal = await _repair_stopping(3, 0)
    assert item.state is ItemState.needs_you
    assert [i.object_ref for i in pipeline.inbox() if i.kind is InboxKind.needs_you] == ["stopping"]
    assert journal.state.limited == {}


def test_the_search_limit_is_empty_while_a_round_can_run() -> None:
    screening = [_screen(r, True) for r in "abcd"]
    assert search_limit(_stopping_ws(screening), 3, 0.4) == ""
    assert search_limit(_stopping_ws(screening), 2, 0.4) == "the search ran its limit of 2 rounds"
    # before any round the first one runs whatever the stage spent
    assert search_limit(Workspace(Ctx(spent=450)), 3, 0.4) == ""  # type: ignore[arg-type]


# -- provider errors ------------------------------------------------------------------------------


def _failed_arxiv() -> SearchReport:
    from logos_hypothesis.literature.models import SourceStats

    return SearchReport(
        papers=[_paper("Alpha study")],
        per_query={"q one": {"openalex": 1, "arxiv": 0}},
        per_source={
            "openalex": SourceStats(),
            "arxiv": SourceStats(errors=["'q one': timeout"]),
        },
    )


def test_a_source_error_is_stored_on_the_entry_of_its_query_and_source() -> None:
    ws, _, call = _setup([_failed_arxiv()])
    call(queries=["q one"])
    errors = {(e["source"], e["query"]): e["error"] for e in ws.get("search_log")}
    assert errors == {("openalex", "q one"): "", ("arxiv", "q one"): "'q one': timeout"}


def test_an_error_that_names_no_query_is_kept_on_its_own_entry() -> None:
    from logos_hypothesis.literature.models import SourceStats

    report = SearchReport(
        per_query={"q one": {"openalex": 0}},
        per_source={"arxiv": SourceStats(errors=["timeout"])},
    )
    ws, _, call = _setup([report])
    call(queries=["q one"])
    (failed,) = [e for e in ws.get("search_log") if e["error"]]
    assert (failed["source"], failed["query"], failed["error"], failed["hits"]) == (
        "arxiv",
        "",
        "timeout",
        0,
    )


def test_code_runs_the_first_round_with_every_string_of_a_locked_protocol_only() -> None:
    from logos_hypothesis.evidence.search import first_search_call

    ws, _, call = _setup([SearchReport(per_query={"q one": {"openalex": 0}})])
    name, args = first_search_call(ws)
    assert name == "run_search" and args.queries == ["q one", "q two"]
    call(queries=["q one"])
    assert first_search_call(ws) is None  # a round has run
    unlocked, _, _ = _setup([], {**PROTOCOL, "locked": False})
    assert first_search_call(unlocked) is None
    assert first_search_call(_setup([], None)[0]) is None


def test_a_source_that_failed_makes_the_search_log_red_and_a_clean_rerun_clears_it() -> None:
    clean = SearchReport(
        papers=[_paper("Alpha study")], per_query={"q one": {"openalex": 1, "arxiv": 2}}
    )
    ws, _, call = _setup([_failed_arxiv(), clean], {**PROTOCOL, "sources": ["openalex", "arxiv"]})
    call(queries=["q one"])
    got = check_search_log(ws)
    assert got.ok is False and "arxiv failed for 1 query" in got.reason
    call(queries=["q one"])
    assert check_search_log(ws).ok


def test_a_round_asks_only_the_sources_the_protocol_names() -> None:
    report = SearchReport(per_query={"q one": {"openalex": 0}})
    _, literature, call = _setup([report], {**PROTOCOL, "sources": ["openalex"]})
    call(queries=["q one"])
    assert literature.calls[0]["sources"] == {"q one": ["openalex"]}


def test_a_rerun_asks_only_the_source_that_failed() -> None:
    clean = SearchReport(per_query={"q one": {"arxiv": 2}})
    _, literature, call = _setup(
        [_failed_arxiv(), clean], {**PROTOCOL, "sources": ["openalex", "arxiv"]}
    )
    call(queries=["q one"])
    # positive control: the first round asks both sources
    assert literature.calls[0]["sources"] == {"q one": ["openalex", "arxiv"]}
    call(queries=["q one"])
    assert literature.calls[1]["sources"] == {"q one": ["arxiv"]}


def test_a_source_the_protocol_adds_later_is_asked_for_a_string_that_ran_before() -> None:
    report = SearchReport(per_query={"q one": {"openalex": 0}})
    ws, literature, call = _setup([report, report], {**PROTOCOL, "sources": ["openalex"]})
    call(queries=["q one"])
    ws.put("protocol", {**PROTOCOL, "sources": ["openalex", "arxiv"]}, Actor.agent)
    call(queries=["q one"])
    assert literature.calls[1]["sources"] == {"q one": ["arxiv"]}


def test_a_round_whose_queries_all_ran_before_is_refused_and_a_new_string_is_not() -> None:
    report = SearchReport(per_query={"q one": {"openalex": 0}})
    ws, literature, call = _setup([report, report])
    call(queries=["q one"])
    refused = call(queries=["q one"])
    assert "already ran" in refused["error"] and len(literature.calls) == 1
    assert "error" not in call(queries=["q one", "q two"])
    assert literature.calls[1]["queries"] == ["q two"]  # the query that ran is not sent again


def _rate_limited() -> SearchReport:
    from logos_hypothesis.literature.models import SourceStats

    return SearchReport(
        per_query={"q one": {"openalex": 0, "semantic_scholar": 0}},
        per_source={
            "openalex": SourceStats(),
            "semantic_scholar": SourceStats(
                errors=[
                    "'q one': semantic_scholar: HTTP 429 (rate limited); circuit breaker opened"
                ]
            ),
        },
    )


def test_a_source_that_answers_429_is_an_external_gap_and_not_an_item_to_repair() -> None:
    named = {**PROTOCOL, "sources": ["openalex", "semantic_scholar"]}
    ws, literature, call = _setup([_rate_limited()], named)
    call(queries=["q one"])
    assert check_search_log(ws).ok
    assert failed_sources(ws.get("search_log"), rate_limited=True) == {
        "semantic_scholar": ["q one"]
    }
    assert failed_sources(ws.get("search_log"), rate_limited=False) == {}
    assert "error" in call(queries=["q one"])  # asking the limited source again is refused
    assert len(literature.calls) == 1


def test_a_query_the_client_never_sent_is_told_apart_from_a_rate_limit_answered() -> None:
    def entry(query: str, error: str) -> dict[str, Any]:
        return {"source": "semantic_scholar", "query": query, "error": error}

    log = [
        entry(
            "answered",
            "'answered': semantic_scholar: HTTP 429 (rate limited); circuit breaker opened",
        ),
        entry("never sent", "'never sent': semantic_scholar: circuit breaker open"),
    ]
    assert unsent_sources(log) == {"semantic_scholar": ["never sent"]}
    # both stay external: neither is a failure code asks an agent to repair
    assert failed_sources(log, rate_limited=True) == {
        "semantic_scholar": ["answered", "never sent"]
    }
    assert failed_sources(log, rate_limited=False) == {}


def test_a_true_zero_without_an_error_keeps_the_search_log_green() -> None:
    report = SearchReport(per_query={"q one": {"openalex": 0, "arxiv": 0}})
    ws, _, call = _setup([report])
    call(queries=["q one"])
    assert check_search_log(ws).ok


def _retracted(title: str, doi: str = "", retracted: bool = True) -> Paper:
    return Paper(
        paper_id="", title=title, doi=doi, abstract="abstract", year=2020, is_retracted=retracted
    )


def test_a_retracted_paper_becomes_a_flagged_record_and_a_sound_one_does_not() -> None:
    report = SearchReport(
        papers=[_retracted("Alpha study"), _retracted("Beta study", retracted=False)],
        per_query={"q one": {"openalex": 2}},
    )
    ws, _, call = _setup([report])
    call(queries=["q one"])
    assert {r["title"]: r["is_retracted"] for r in ws.get("records")} == {
        "Alpha study": True,
        "Beta study": False,
    }


def test_a_later_report_of_a_retraction_excludes_the_screened_record_and_counts_it() -> None:
    first = SearchReport(
        papers=[_retracted("Alpha study", "10.1/a", False)], per_query={"q one": {"openalex": 1}}
    )
    later = SearchReport(
        papers=[_retracted("Alpha study", "10.1/a")], per_query={"q two": {"openalex": 1}}
    )
    ws, _, call = _setup([first, later])
    call(queries=["q one"])
    [record] = ws.get("records")
    ws.put("screening", [_screen(record["record_id"], True)], Actor.agent)
    call(queries=["q two"])
    [screening] = ws.get("screening")
    assert screening["include"] is False and screening["reason"] == "retracted"
    assert ws.get("records")[0]["is_retracted"] is True
    assert ws.get("prisma")["excluded_by_reason"] == {"retracted": 1}


def test_a_source_that_fails_or_stays_silent_keeps_a_stored_retraction() -> None:
    first = SearchReport(
        papers=[_retracted("Alpha study", "10.1/a")], per_query={"q one": {"openalex": 1}}
    )
    failed = SearchReport(
        papers=[_retracted("Alpha study", "10.1/a", False)],
        per_query={"q two": {"openalex": 0}},
        per_source={"openalex": SourceStats(errors=["'q two': timeout"])},
    )
    ws, _, call = _setup([first, failed])
    call(queries=["q one"])
    result = call(queries=["q two"])
    assert ws.get("records")[0]["is_retracted"] is True
    assert result["provider_errors"]
    assert ws.get("search_log")[-1]["error"]


def test_records_read_on_a_title_alone_do_not_count_toward_the_floor() -> None:
    # Four records are screened, two of them on a title alone: only two were read in full.
    unread = {"title_only": True}
    screening = [
        _screen("a", True),
        _screen("b", False, ExclusionReason.language),
        {**_screen("c", False, ExclusionReason.no_abstract), **unread},
        {**_screen("d", False, ExclusionReason.no_abstract), **unread},
    ]
    result = check_stopping(_stopping_ws(screening), 2, min_screened=4)
    assert not result.ok and "2 records are screened" in result.reason
    assert check_stopping(_stopping_ws(screening), 2, min_screened=2).ok


def test_a_round_stores_each_querys_records_in_the_sources_rank_order() -> None:
    alpha, beta, gamma = _paper("Alpha study", "10.1/a"), _paper("Beta study"), _paper("Gamma")
    report = SearchReport(
        papers=[alpha, beta, gamma],
        per_query={"q one": {"openalex": 2, "arxiv": 2}, "q two": {"openalex": 1}},
        # arxiv's first hit is the same work as openalex's second, matched by its title
        ranked={
            "q one": {
                "openalex": [alpha, beta],
                "arxiv": [_paper("BETA study!"), gamma],
            },
            "q two": {"openalex": [gamma]},
        },
    )
    ws, _, call = _setup([report])
    call(queries=["q one", "q two"])
    ids = {r["title"]: r["record_id"] for r in ws.get("records")}
    # first hits of every source, then second hits, each record once
    assert ws.get("search_ranks") == {
        "q one": [ids["Alpha study"], ids["Beta study"], ids["Gamma"]],
        "q two": [ids["Gamma"]],
    }


def test_the_multi_source_search_keeps_each_sources_rank_order() -> None:
    from logos_hypothesis.literature.search import MultiSourceSearch

    class Source:
        def __init__(self, name: str, titles: list[str]) -> None:
            self.name, self.titles = name, titles

        async def search(self, query: str, *, limit: int, year_min: int = 0) -> list[Paper]:
            return [_paper(t) for t in self.titles]

    search = MultiSourceSearch([Source("a", ["Two", "One"]), Source("b", ["Three"])])
    report = asyncio.run(search.search(["q"], limit=5))
    assert [p.title for p in report.ranked["q"]["a"]] == ["Two", "One"]
    assert [p.title for p in report.ranked["q"]["b"]] == ["Three"]
