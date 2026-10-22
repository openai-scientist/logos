"""The literature scout and the novelty probe through a whole run, with a scripted agent model."""

from __future__ import annotations

import json
from typing import Any

import pytest
from logos_engine.testing import tool_reply

from logos_hypothesis import names
from logos_hypothesis.literature.dedup import deduplicate
from logos_hypothesis.literature.models import Author, Paper, SourceRecord
from tests.fixtures import FixtureLiterature, ToolFixtureLLM
from tests.fixtures.fixture_literature import make_fixture_papers
from tests.support import output, output_json, published

pytestmark = pytest.mark.slow


def found_paper(n: int) -> Paper:
    title = f"Napping before exams and student grades, trial {n}"
    return Paper(
        paper_id="",
        title=title,
        authors=(Author(f"Nora Finder{n}"),),
        year=2022,
        abstract=(
            f"We study {title.lower()} using a controlled design with participants "
            f"and report effects on outcomes (study {n})."
        ),
        venue="Sleep Health",
        citation_count=n,
        doi=f"10.9999/found.{n}",
        source_records=(SourceRecord("openalex", f"https://openalex.org/W{9000 + n}"),),
    )


def pid(paper: Paper) -> str:
    return deduplicate([paper])[0][0].paper_id


def step_count(messages: list[dict[str, Any]]) -> int:
    """Tool results the agent has read so far."""
    return sum(1 for m in messages if m["role"] == "tool")


def candidates(h, run_id: str) -> list[dict[str, Any]]:
    text = output(h, run_id, "search", "s04.candidates.jsonl").decode()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# -- the literature scout --------------------------------------------------------------------

FIRST = make_fixture_papers()[0]
NAP, CITER = found_paper(1), found_paper(2)


def scout_literature() -> FixtureLiterature:
    return FixtureLiterature(
        by_query={"napping exam scores": [NAP]},
        links={pid(FIRST): {"citations": [CITER]}},
    )


def scout_agent(*, finish: bool = True):
    def agent(messages: list[dict[str, Any]]):
        assert "literature scout" in messages[0]["content"]
        step = step_count(messages)
        if not finish:
            return tool_reply(("search", {"query": f"never ending {step}"}))
        if step == 0:
            return tool_reply(("search", {"query": "napping exam scores"}))
        if step == 1:
            return tool_reply(("citations", {"paper_id": pid(FIRST)}))
        add = [
            {"paper_id": pid(NAP), "why": "naps and exam grades"},
            {"paper_id": pid(CITER), "why": "cites a strong hit"},
        ]
        return tool_reply(("finish", {"add": add, "notes": "searched naps"}))

    return agent


async def test_the_scout_adds_papers_it_found_and_they_reach_the_screen(make):
    llm = ToolFixtureLLM(agent=scout_agent())
    lit = scout_literature()
    h = await make(llm=llm, literature=lit, literature_scout=True)
    run_id = await h.create("auto")
    await published(h, run_id)

    rows = {r["paper_id"]: r for r in candidates(h, run_id)}
    assert {pid(NAP), pid(CITER)} <= set(rows)
    for paper in (NAP, CITER):  # same provenance as a paper of the planned queries
        assert rows[pid(paper)]["source_records"][0]["provider"] == "openalex"
    assert lit.followed == [(pid(FIRST), "citations")]
    meta = output_json(h, run_id, "search", "s04.search_meta.json")
    record = meta["literature_scout"]
    assert record["stopped"] == "finished" and record["notes"] == "searched naps"
    assert {a["paper_id"]: a["found_by"] for a in record["added"]} == {
        pid(NAP): "search: napping exam scores",
        pid(CITER): f"citations: {pid(FIRST)}",
    }
    assert record["problems"] == [] and len(record["calls"]) == 2
    bib = output(h, run_id, "search", "s04.references.bib").decode()
    assert "trial 1" in bib and "trial 2" in bib
    screened = " ".join(c.user for c in llm.calls if c.key == "literature_screen")
    assert pid(NAP) in screened and pid(CITER) in screened
    # the agent's tokens are charged to the stage role
    assert h.platform.of_type("run.cost")[-1].payload["usage"]["stage"]["input_tokens"] > 0


async def test_agents_run_on_children_of_the_stage_budget(make, monkeypatch):
    from logos_hypothesis import workspace
    from logos_hypothesis.science import literature_scout

    real, seen = workspace.run_agent, []

    async def spy(ctx, name, **kwargs):
        before = ctx.budget.used
        result = await real(ctx, name, **kwargs)
        seen.append((name, ctx.budget.used - before))
        return result

    monkeypatch.setattr(workspace, "run_agent", spy)
    h = await make(
        llm=ToolFixtureLLM(agent=scout_agent()),
        literature=scout_literature(),
        literature_scout=True,
    )
    run_id = await h.create("auto")
    await published(h, run_id)
    spent = next(tokens for name, tokens in seen if name == literature_scout.NAME)
    assert 0 < spent <= literature_scout.MAX_TOKENS  # charged to the stage, within its cap


async def test_the_scout_cannot_add_a_paper_no_tool_returned(make):
    def agent(messages):
        if step_count(messages) == 0:
            return tool_reply(("search", {"query": "napping exam scores"}))
        invented = {"paper_id": "p-invented", "why": "guessed"}
        add = [{"paper_id": pid(NAP), "why": "found"}]
        later = step_count(messages) > 1  # the rejection was read: fix the answer
        return tool_reply(("finish", {"add": add if later else [*add, invented]}))

    h = await make(
        llm=ToolFixtureLLM(agent=agent), literature=scout_literature(), literature_scout=True
    )
    run_id = await h.create("auto")
    await published(h, run_id)
    record = output_json(h, run_id, "search", "s04.search_meta.json")["literature_scout"]
    assert [a["paper_id"] for a in record["added"]] == [pid(NAP)]
    assert "p-invented" not in {r["paper_id"] for r in candidates(h, run_id)}


async def test_a_scout_that_hits_the_turn_limit_keeps_the_planned_corpus(make):
    llm = ToolFixtureLLM(agent=scout_agent(finish=False))
    h = await make(llm=llm, literature=scout_literature(), literature_scout=True)
    run_id = await h.create("auto")
    await published(h, run_id)
    assert len(llm.agent_calls) == 12  # AgentLimits.max_turns
    assert {r["paper_id"] for r in candidates(h, run_id)} == {pid(p) for p in make_fixture_papers()}
    record = output_json(h, run_id, "search", "s04.search_meta.json")["literature_scout"]
    assert record["stopped"] == "turns" and record["added"] == [] and record["problems"]
    texts = [str(e.payload.get("text")) for e in h.platform.of_type(names.WARNING)]
    assert any("literature scout stopped (turns)" in t for t in texts)


async def test_with_the_setting_off_no_agent_runs(make):
    llm = ToolFixtureLLM(agent=scout_agent())
    h = await make(llm=llm, literature=scout_literature())
    run_id = await h.create("auto")
    await published(h, run_id)
    assert llm.agent_calls == []
    assert "literature_scout" not in output_json(h, run_id, "search", "s04.search_meta.json")
    assert {r["paper_id"] for r in candidates(h, run_id)} == {pid(p) for p in make_fixture_papers()}


# -- the novelty probe -----------------------------------------------------------------------

PRIOR = found_paper(5)


def probe_literature() -> FixtureLiterature:
    return FixtureLiterature(by_query={"nap exam prior work": [PRIOR]})


def hypothesis_of(messages: list[dict[str, Any]]) -> str:
    task = messages[1]["content"]
    return json.loads(task.split("Hypothesis:\n", 1)[1].split("\n\n", 1)[0])["id"]


def probe_agent(*, stall: set[str] = frozenset()):
    """H1 finds PRIOR by its own search and calls it related; the other hypotheses are new. The
    hypotheses in ``stall`` search for ever."""

    def agent(messages: list[dict[str, Any]]):
        assert "has already been tested" in messages[0]["content"]
        hid, step = hypothesis_of(messages), step_count(messages)
        if hid in stall:
            return tool_reply(("search", {"query": f"stalled {step}"}))
        if step == 0:
            return tool_reply(("search", {"query": "nap exam prior work"}))
        if hid == "H1":
            verdict = {"verdict": "related", "paper_ids": [pid(PRIOR)], "reason": "same outcome"}
        else:
            verdict = {"verdict": "new", "paper_ids": [], "reason": "nothing close"}
        return tool_reply(("finish", verdict))

    return agent


async def test_the_probe_gives_the_verdict_and_names_only_papers_it_saw(make):
    llm = ToolFixtureLLM(agent=probe_agent())
    h = await make(llm=llm, literature=probe_literature(), novelty_probe=True)
    run_id = await h.create("auto")
    await published(h, run_id)

    report = output_json(h, run_id, "verify", "s08.novelty_report.json")
    rows = {r["hypothesis_id"]: r for r in report["per_hypothesis"]}
    assert rows["H1"]["verdict"] == "related" and rows["H2"]["verdict"] == "new"
    assert llm.count("novelty_judge") == 0  # the chain's judge was never needed
    # H1 names a paper the chain never gave it: the report keeps it, with its record
    assert rows["H1"]["closest_paper"]["paper_id"] == pid(PRIOR)
    assert pid(PRIOR) in rows["H1"]["papers_read"]
    assert [p["paper_id"] for p in report["similar_papers"]] == [pid(PRIOR)]
    assert report["disclaimer"] == "heuristic assessment, not proof of novelty"
    assert report["probe"]["H1"]["stopped"] == "finished" and not report["probe"]["H1"]["fallback"]
    assert report["probe"]["H1"]["calls"][0]["argument"] == "nap exam prior work"
    assert report["novelty_score"] is not None and report["judge_errors"] == []


async def test_a_probe_that_hits_the_turn_limit_falls_back_to_the_chain(make):
    llm = ToolFixtureLLM(agent=probe_agent(stall={"H2"}))
    h = await make(llm=llm, literature=probe_literature(), novelty_probe=True)
    run_id = await h.create("auto")
    await published(h, run_id)

    report = output_json(h, run_id, "verify", "s08.novelty_report.json")
    probe = report["probe"]
    assert probe["H2"]["stopped"] == "turns" and probe["H2"]["fallback"]
    assert not probe["H1"]["fallback"] and not probe["H3"]["fallback"]
    # the chain judged only the stalled hypothesis; the fixture judge calls its first one related
    assert llm.count("novelty_judge") == 1
    rows = {r["hypothesis_id"]: r for r in report["per_hypothesis"]}
    assert rows["H2"]["verdict"] == "related" and rows["H1"]["verdict"] == "related"
    assert rows["H3"]["verdict"] == "new"


async def test_with_the_setting_off_the_chain_judges_and_no_agent_runs(make):
    llm = ToolFixtureLLM(agent=probe_agent())
    h = await make(llm=llm, literature=probe_literature())
    run_id = await h.create("auto")
    await published(h, run_id)
    assert llm.agent_calls == [] and llm.count("novelty_judge") == 1
    assert "probe" not in output_json(h, run_id, "verify", "s08.novelty_report.json")
