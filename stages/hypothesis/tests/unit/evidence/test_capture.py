"""The coverage of the search: hits and eligible records per source, their overlap, and Chapman's
capture-recapture estimate of the eligible records no source found."""

import asyncio
from typing import Any

import pytest
from logos_engine.budget import TokenBudget
from logos_engine.harness import Actor, Workspace, bound_workspace

from logos_hypothesis.evidence.capture import chapman, estimate, search_coverage
from logos_hypothesis.evidence.models import CAPTURE_ASSUMPTION, Prisma
from logos_hypothesis.evidence.search import search_tools
from logos_hypothesis.handoff import build_literature_base
from logos_hypothesis.literature.models import Paper, SearchReport
from logos_hypothesis.settings import HypothesisSettings
from logos_hypothesis.story import build_story

QUERY = "remote work job satisfaction"
PROTOCOL = {
    "version": 1,
    "question": "Does remote work relate to job satisfaction?",
    "peco": {
        "population": "developers",
        "exposure": "remote work",
        "comparator": "office work",
        "outcome": "job satisfaction",
    },
    "exposures": [{"key": "remote", "label": "remote work", "columns": [], "terms": []}],
    "outcomes": [{"key": "sat", "label": "job satisfaction", "columns": [], "terms": []}],
    "inclusion": ["empirical"],
    "exclusion": ["opinion"],
    "sources": ["openalex", "crossref"],
    "search_strings": [QUERY],
    "year_min": 0,
    "locked": True,
}


def test_chapman_against_hand_computed_values() -> None:
    # (10 + 1)(8 + 1) / (5 + 1) - 1 = 99 / 6 - 1 = 15.5
    assert chapman(10, 8, 5) == pytest.approx(15.5)
    # full overlap: (6 + 1)(6 + 1) / (6 + 1) - 1 = 6, all eligible records were found
    assert chapman(6, 6, 6) == pytest.approx(6.0)
    # no overlap: not defined
    assert chapman(3, 4, 0) is None
    with pytest.raises(ValueError):
        chapman(2, 5, 3)


def test_the_estimate_over_the_two_sources_with_most_eligible_records() -> None:
    found = estimate(
        {
            "openalex": {f"r{i}" for i in range(10)},
            "crossref": {f"r{i}" for i in range(5, 13)},
            "arxiv": {"r0"},
        }
    )
    assert found.sources == ["openalex", "crossref"]
    assert (found.first, found.second, found.both, found.found) == (10, 8, 5, 13)
    assert found.total == pytest.approx(15.5)
    assert found.missed == pytest.approx(2.5)
    assert found.undefined == "" and found.assumption == CAPTURE_ASSUMPTION


def test_full_overlap_estimates_nothing_missed() -> None:
    same = {f"r{i}" for i in range(6)}
    found = estimate({"openalex": same, "crossref": set(same)})
    assert (found.total, found.missed) == (6.0, 0.0)


def test_no_overlap_is_not_defined_and_says_so() -> None:
    found = estimate({"openalex": {"a", "b", "c"}, "crossref": {"d", "e", "f", "g"}})
    assert (found.sources, found.first, found.second, found.both) == (
        ["crossref", "openalex"],
        4,
        3,
        0,
    )
    assert found.total is None and found.missed is None
    assert "share none" in found.undefined


def test_one_source_is_not_defined() -> None:
    found = estimate({"openalex": {"a", "b"}})
    assert found.missed is None and "fewer than two sources" in found.undefined


def _entry(round_: int, query: str, source: str, ids: list[str]) -> dict[str, Any]:
    return {
        "round": round_,
        "query": query,
        "source": source,
        "date": "2026-11-06",
        "hits": len(ids),
        "limit": 20,
        "error": "",
        "record_ids": ids,
    }


def _screened(record_id: str, include: bool) -> dict[str, Any]:
    return {"record_id": record_id, "include": include}


def test_coverage_counts_each_round_and_cell_and_only_screened_records_as_eligible() -> None:
    amended = {
        **PROTOCOL,
        "version": 2,
        "exposures": [
            {"key": "remote", "label": "remote work", "columns": [], "terms": ["telework"]}
        ],
    }
    log = [
        _entry(1, QUERY, "openalex", ["a", "b", "c"]),
        _entry(1, QUERY, "crossref", ["b", "c", "d"]),
        _entry(2, "telework job satisfaction", "openalex", ["e"]),
        _entry(2, "telework job satisfaction", "crossref", ["c", "e"]),
    ]
    # d was never screened; a is excluded
    screening = [_screened("a", False), *(_screened(r, True) for r in ("b", "c", "e"))]
    first, second = search_coverage(log, screening, [PROTOCOL, amended])

    assert first.round == 1
    assert first.hits_by_source == {"crossref": 3, "openalex": 3}
    assert first.eligible_by_source == {"crossref": 2, "openalex": 2}
    assert [(o.sources, o.both) for o in first.overlap] == [(["crossref", "openalex"], 2)]
    assert first.unscreened == 1
    # (2 + 1)(2 + 1) / (2 + 1) - 1 = 2: both found the same two
    assert (first.estimate.total, first.estimate.missed) == (2.0, 0.0)

    assert second.round == 2
    assert second.eligible_by_source == {"crossref": 3, "openalex": 3}
    # openalex {b, c, e}, crossref {b, c, e}: d stays out, as it is not screened
    assert second.estimate.both == 3 and second.unscreened == 1
    assert [(c.exposure, c.outcome) for c in second.cells] == [("remote", "sat")]
    assert second.cells[0].hits_by_source == {"crossref": 5, "openalex": 4}


class _Ctx:
    def __init__(self) -> None:
        self.settings = HypothesisSettings(literature_max_results_per_query=20)
        self.budget = TokenBudget(1000, name="stage", used=0)

    def write(self, name: str, value: Any) -> None:
        return None

    def emit(self, kind: str, payload: dict[str, Any], **_: Any) -> None:
        return None


class _Literature:
    def __init__(self, report: SearchReport) -> None:
        self.report = report

    async def search(
        self, queries: list[str], *, limit: int, year_min: int = 0, sources: Any = None
    ) -> SearchReport:
        return self.report


def _paper(name: str) -> Paper:
    return Paper(paper_id="", title=f"Study {name}", doi=f"10.1/{name}", abstract="a", year=2020)


def test_a_round_with_two_sources_prints_the_estimate_in_the_prisma_report() -> None:
    openalex = [_paper(n) for n in "abcdeg"]
    crossref = [_paper(n) for n in "cdef"]
    report = SearchReport(
        papers=[_paper(n) for n in "abcdefg"],
        per_query={QUERY: {"openalex": 6, "crossref": 4}},
        ranked={QUERY: {"openalex": openalex, "crossref": crossref}},
    )
    ctx = _Ctx()
    ws = Workspace(ctx)  # type: ignore[arg-type]
    ws.put("protocol", PROTOCOL, Actor.agent)
    tool = search_tools(lambda _ctx: _Literature(report))[0].tool
    with bound_workspace(ws):
        asyncio.run(tool.run(ctx, tool.args(queries=[QUERY])))
    log = ws.get("search_log")
    assert [len(e["record_ids"]) for e in log] == [6, 4]

    by_title = {r["title"]: r["record_id"] for r in ws.get("records")}
    eligible = {"a", "b", "c", "d", "f"}
    screening = [
        {
            "record_id": by_title[f"Study {n}"],
            "protocol_version": 1,
            "decisions": [
                {
                    "record_id": by_title[f"Study {n}"],
                    "screener": "first",
                    "include": n in eligible,
                    "score": 0.9,
                    "reason": None if n in eligible else "wrong_design",
                }
            ],
            "include": n in eligible,
            "reason": None if n in eligible else "wrong_design",
        }
        for n in "abcdef"  # g is not screened
    ]
    ws.put("screening", screening, Actor.agent)

    # openalex eligible {a, b, c, d} = 4, crossref {c, d, f} = 3, both {c, d} = 2:
    # (4 + 1)(3 + 1) / (2 + 1) - 1 = 17 / 3 = 5.67; found 5, missed 0.67
    flow = Prisma.model_validate(build_literature_base(ws).prisma_flow)
    last = flow.coverage[-1].estimate
    assert last.sources == ["openalex", "crossref"]
    assert (last.first, last.second, last.both, last.found) == (4, 3, 2, 5)
    assert last.total == pytest.approx(5.67) and last.missed == pytest.approx(0.67)
    assert flow.coverage[-1].unscreened == 1

    story = build_story(ws)
    facts = {f.key: f.value for f in story.facts}
    assert facts["search.capture.missed"] == pytest.approx(0.7)
    assert facts["search.capture.unscreened"] == 1
    line = next(lim.text for lim in story.limitations if "capture-recapture" in lim.text)
    assert "{{search.capture.missed}}" in line and CAPTURE_ASSUMPTION in line
    figure = next(f for f in story.figures if f.kind == "prisma_flow")
    assert figure.data["coverage"]["estimate"]["missed"] == pytest.approx(0.67)


def test_the_prisma_report_says_when_the_estimate_is_not_defined() -> None:
    ctx = _Ctx()
    ws = Workspace(ctx)  # type: ignore[arg-type]
    ws.put("protocol", PROTOCOL, Actor.agent)
    ws.put(
        "search_log",
        [_entry(1, QUERY, "openalex", ["a"]), _entry(1, QUERY, "crossref", ["b"])],
        Actor.agent,
    )
    ws.put("records", [], Actor.agent)
    story = build_story(ws)
    line = next(lim.text for lim in story.limitations if "capture-recapture" in lim.text)
    assert "is not defined" in line and "share none" in line
    assert "search.capture.missed" not in {f.key for f in story.facts}
