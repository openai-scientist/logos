"""The literature tools of the scout and the novelty probe, and the checks on their answers."""

from __future__ import annotations

import dataclasses
from datetime import date

import pytest
from logos_engine import Trace

from logos_hypothesis.literature.dedup import deduplicate
from logos_hypothesis.literature.models import Author, Paper, SourceRecord
from logos_hypothesis.literature.search import MultiSourceSearch
from logos_hypothesis.literature.tools import (
    INSPECT_ABSTRACT_CHARS,
    LIST_ABSTRACT_CHARS,
    MAX_RESULTS,
    LiteratureTools,
)
from logos_hypothesis.science import literature_scout, novelty_probe
from logos_hypothesis.science.agent_tools import SEEN
from tests.fixtures import FixtureLiterature
from tests.unit.test_literature_expand import openalex_handler, search_for, seed


def with_ids(papers: list[Paper]) -> list[Paper]:
    return deduplicate(papers)[0]


def numbered(count: int, *, abstract: str = "Sleep and exams of students. " * 80) -> list[Paper]:
    return [
        Paper(
            paper_id="",
            title=f"Sleep and exam scores, study {n}",
            authors=(Author("A B"),),
            year=2020,
            abstract=abstract,
            doi=f"10.4444/n.{n}",
            citation_count=n,
            source_records=(SourceRecord("openalex", f"https://openalex.org/W{n}"),),
        )
        for n in range(count)
    ]


def desk(literature: FixtureLiterature, **kwargs) -> LiteratureTools:
    return LiteratureTools(literature, limit=20, **kwargs)


# -- the tools -------------------------------------------------------------------------------


async def test_search_returns_compact_capped_results_and_remembers_them() -> None:
    lit = FixtureLiterature(by_query={"nap": numbered(MAX_RESULTS + 5)})
    tools = desk(lit)
    result = await tools.search("  nap ")
    assert len(result["papers"]) == MAX_RESULTS and result["omitted"] == 5
    first = result["papers"][0]
    assert set(first) == {"paper_id", "title", "year", "abstract_start"}
    assert len(first["abstract_start"]) == LIST_ABSTRACT_CHARS
    assert [p["paper_id"] for p in result["papers"]] == tools.calls[0]["returned"]
    assert set(tools.calls[0]["returned"]) <= set(tools.papers)
    assert tools.calls[0]["tool"] == "search" and lit.calls == [["nap"]]


async def test_search_rejects_an_empty_or_long_query() -> None:
    tools = desk(FixtureLiterature())
    with pytest.raises(ValueError, match="empty"):
        await tools.search("   ")
    with pytest.raises(ValueError, match="characters"):
        await tools.search("word " * 60)


async def test_inspect_gives_the_longer_abstract_of_a_known_paper_only() -> None:
    papers = with_ids(numbered(2))
    tools = desk(FixtureLiterature(), seeds=papers)
    view = await tools.inspect(papers[0].paper_id)
    assert len(view["abstract_start"]) == INSPECT_ABSTRACT_CHARS
    assert view["venue"] is None and view["citation_count"] == papers[0].citation_count
    with pytest.raises(ValueError, match="unknown paper_id"):
        await tools.inspect("p-never-seen")


async def test_references_and_citations_return_linked_papers() -> None:
    papers = with_ids(numbered(3))
    lit = FixtureLiterature(
        links={papers[0].paper_id: {"references": [papers[1]], "citations": [papers[2]]}}
    )
    tools = desk(lit, seeds=[papers[0]])
    refs = await tools.references(papers[0].paper_id)
    cites = await tools.citations(papers[0].paper_id)
    assert [p["paper_id"] for p in refs["papers"]] == [papers[1].paper_id]
    assert [p["paper_id"] for p in cites["papers"]] == [papers[2].paper_id]
    assert lit.followed == [(papers[0].paper_id, "references"), (papers[0].paper_id, "citations")]
    # a paper returned by a link can be followed next
    assert papers[1].paper_id in tools.papers
    with pytest.raises(ValueError, match="unknown paper_id"):
        await tools.citations("p-never-seen")


async def test_a_source_without_links_is_an_error_the_agent_can_read() -> None:
    class NoLinks:
        async def search(self, queries, *, limit, year_min=0):
            raise AssertionError

    (paper,) = with_ids(numbered(1))
    tools = LiteratureTools(NoLinks(), limit=5, seeds=[paper])
    with pytest.raises(ValueError, match="cannot follow"):
        await tools.references(paper.paper_id)


class DatedProvider:
    name = "openalex"

    def __init__(self, papers: list[Paper]) -> None:
        self.papers = papers

    async def search(self, query, *, limit, year_min=0, published_before=None):
        return [dataclasses.replace(p) for p in self.papers]


async def test_search_honours_the_published_before_cut_off() -> None:
    old, new = numbered(2)
    old = dataclasses.replace(old, published="2019-05-01", year=2019)
    new = dataclasses.replace(new, published="2023-05-01", year=2023)
    literature = MultiSourceSearch(
        [DatedProvider([old, new])], inter_query_delay=0, published_before=date(2020, 1, 1)
    )
    result = await LiteratureTools(literature, limit=10).search("sleep")
    assert [p["year"] for p in result["papers"]] == [2019]


async def test_multi_source_follow_reads_one_direction_and_honours_the_cut_off() -> None:
    requests: list = []
    literature = search_for(openalex_handler(requests), published_before=date(2025, 1, 1))
    cites = await literature.follow(seed(1), "citations", limit=25)
    assert [p.citation_count for p in cites.papers] == [11]  # the 2031 work is cut
    refs = await literature.follow(seed(1), "references", limit=25)
    assert [p.citation_count for p in refs.papers] == [11, 10]
    none = await literature.follow(seed(2, openalex=False), "references", limit=25)
    assert none.skipped and none.papers == []


# -- the checks on the final answers ---------------------------------------------------------


def answer(*ids: str, why: str = "bears on the topic") -> literature_scout.ScoutAnswer:
    return literature_scout.ScoutAnswer(
        add=[literature_scout.Addition(paper_id=i, why=why) for i in ids]
    )


def test_the_scout_may_add_only_papers_a_tool_returned() -> None:
    assert literature_scout.check_answer(answer("p-1", "p-2"), {"p-1", "p-2", "p-3"}, 5) == []
    problems = literature_scout.check_answer(answer("p-1", "p-9"), {"p-1"}, 5)
    assert len(problems) == 1 and "p-9" in problems[0]


def test_the_scout_is_capped_and_adds_each_paper_once_with_a_reason() -> None:
    seen = {"p-1", "p-2", "p-3"}
    assert "at most 2" in literature_scout.check_answer(answer("p-1", "p-2", "p-3"), seen, 2)[0]
    assert "once" in literature_scout.check_answer(answer("p-1", "p-1"), seen, 5)[0]
    assert "why" in literature_scout.check_answer(answer("p-1", why=" "), seen, 5)[0]


def test_the_scout_finish_reads_the_ids_the_trace_observed() -> None:
    finish = literature_scout._finish(5)
    trace = Trace()
    trace._observe(SEEN, ["p-1"])
    assert finish.check(answer("p-1"), trace) == []
    assert finish.check(answer("p-2"), trace)


def verdict(kind: str, *ids: str, reason: str = "the abstract decides") -> novelty_probe.Verdict:
    return novelty_probe.Verdict(verdict=kind, paper_ids=list(ids), reason=reason)


def test_a_probe_verdict_names_only_papers_it_was_given_or_found() -> None:
    allowed = {"p-1", "p-2"}
    assert novelty_probe.check_verdict("H1", verdict("tested", "p-1"), allowed) == []
    problems = novelty_probe.check_verdict("H1", verdict("tested", "p-9"), allowed)
    assert problems and "p-9" in problems[0]


def test_a_probe_verdict_drops_unknown_ids_when_others_remain() -> None:
    answer_ = verdict("related", "p-1", "p-9")
    assert novelty_probe.check_verdict("H1", answer_, {"p-1"}) == []
    assert answer_.paper_ids == ["p-1"]


def test_a_probe_verdict_follows_the_chain_rules() -> None:
    allowed = {"p-1"}
    assert novelty_probe.check_verdict("H1", verdict("new", "p-1"), allowed)  # "new" names none
    assert novelty_probe.check_verdict("H1", verdict("related"), allowed)  # names no paper
    assert novelty_probe.check_verdict("H1", verdict("new", reason=" "), allowed)  # no reason
    assert novelty_probe.check_verdict("H1", verdict("new"), allowed) == []


def test_the_probe_finish_accepts_given_and_observed_ids() -> None:
    finish = novelty_probe._finish("H1", {"p-1"})
    trace = Trace()
    trace._observe(SEEN, ["p-2"])
    assert finish.check(verdict("tested", "p-1", "p-2"), trace) == []
    assert finish.check(verdict("tested", "p-3"), trace)


# -- a resumed agent -------------------------------------------------------------------------


async def test_a_new_process_rebuilds_the_desk_from_the_agent_log() -> None:
    from logos_engine import AgentLimits, Finish, StandaloneHost, run_agent
    from logos_engine.budget import TokenBudget
    from logos_engine.context import UsageMeter
    from logos_engine.host import MemoryLogStore
    from logos_engine.testing import tool_reply
    from pydantic import BaseModel

    from logos_hypothesis.science.agent_tools import literature_tools, restore_desk

    class Picked(BaseModel):
        paper_id: str

    papers = with_ids(numbered(2))
    lit = FixtureLiterature(by_query={"nap": papers})
    first_id = papers[0].paper_id

    class Script:
        def __init__(self, replies):
            self.replies, self.calls = list(replies), 0

        def complete(self, messages, tools, **kwargs):
            self.calls += 1
            return self.replies.pop(0)

    def host(llm) -> StandaloneHost:
        budget = TokenBudget(10**6, name="stage")
        return StandaloneHost(llm, budget=budget, usage=UsageMeter(budget=budget), logs=logs)

    async def run(llm, table: LiteratureTools):
        return await run_agent(
            host(llm),
            "probe",
            role="stage",
            system="s",
            task="t",
            tools=literature_tools(table),
            finish=Finish(Picked, lambda out, trace: []),
            limits=AgentLimits(max_turns=4),
            key="probe",
            restore=restore_desk(table),
        )

    logs = MemoryLogStore()
    search = tool_reply(("search", {"query": " nap "}))
    pick = tool_reply(("finish", {"paper_id": first_id}))
    first = desk(lit)
    done = await run(Script([search, pick]), first)
    assert done.stopped == "finished"

    later = desk(lit)  # a new process: only the seeds
    again = Script([])
    replay = await run(again, later)
    assert replay.metrics["replayed"] is True and again.calls == 0
    assert later.papers[first_id] == first.papers[first_id]  # a replayed answer can be resolved
    assert later.calls == first.calls
