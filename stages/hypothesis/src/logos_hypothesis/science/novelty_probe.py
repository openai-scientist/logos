"""Stage 8, optional novelty judge that searches: an agent per hypothesis.

The fixed chain (one search, the five closest papers, one judge call) reads a miss as "new". The
probe replaces its judge step: for each hypothesis an agent searches with several phrasings, reads
abstracts of close hits and follows citations of the closest, then gives the verdict the chain's
judge gives. Code checks the verdict with the chain's validator and accepts only papers the agent
was given or a tool returned. A hypothesis whose agent stops by limit or error goes to the chain's
judge instead.
"""

from __future__ import annotations

from typing import Any, Literal

from logos_engine import AgentLimits, Finish, Trace
from pydantic import BaseModel, Field

from logos_hypothesis.literature.models import Paper
from logos_hypothesis.literature.novelty import Judge
from logos_hypothesis.literature.tools import LiteratureTools, paper_view
from logos_hypothesis.pipeline.contracts import check_novelty_judgements
from logos_hypothesis.pipeline.models import StageContext
from logos_hypothesis.science.agent_tools import SEEN, literature_tools
from logos_hypothesis.science.base import StageFailure, compact_json, gather_limited

NAME = "novelty_probe"
MAX_TURNS = 10
MAX_TOKENS = 100_000
_HYPOTHESIS_FIELDS = ("id", "statement", "exposure", "outcome", "conditions", "prediction")


class Verdict(BaseModel):
    verdict: Literal["tested", "related", "new"]  # contracts.NOVELTY_VERDICTS
    paper_ids: list[str] = Field(default_factory=list)
    reason: str


def check_verdict(hid: str, answer: Verdict, allowed: set[str]) -> list[str]:
    """Problems with a verdict, by the chain's own validator. Ids outside ``allowed`` are dropped
    when others remain (or the verdict is "new") and are a problem otherwise; ``answer`` is
    updated to the ids that stay."""
    row = {"hypothesis_id": hid, **answer.model_dump()}
    findings = check_novelty_judgements({"judgements": [row]}, {hid: allowed})
    answer.paper_ids = list(row["paper_ids"])
    return [*findings.errors, *findings.soft]


def _finish(hid: str, given: set[str]) -> Finish[Verdict]:
    def check(answer: Verdict, trace: Trace) -> list[str]:
        return check_verdict(hid, answer, given | trace.seen(SEEN))

    return Finish(Verdict, check)


def _row(paper: Paper) -> dict[str, Any]:
    """A paper as ``check_novelty`` keeps it."""
    return {
        "paper_id": paper.paper_id, "title": paper.title, "year": paper.year,
        "venue": paper.venue, "citation_count": paper.citation_count, "url": paper.url,
        "cite_key": paper.cite_key, "abstract": paper.abstract,
    }  # fmt: skip


def _paper(given: dict[str, Any], known: dict[str, Paper]) -> Paper:
    """The full record of a paper the chain gave, when the run has it (links need its ids)."""
    paper_id = str(given["paper_id"])
    return known.get(paper_id) or Paper(
        paper_id=paper_id,
        title=str(given.get("title", "")),
        year=int(given.get("year") or 0),
        abstract=str(given.get("abstract", "")),
    )


async def _probe(
    ctx: StageContext, item: dict[str, Any], known: dict[str, Paper], year_min: int
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """The verdict row (None when the agent did not finish) and the record of its work."""
    assert ctx.agent is not None  # checked by ``probing_judge``
    settings = ctx.settings
    hypothesis = item["hypothesis"]
    hid = str(hypothesis["id"])
    given_papers = [_paper(p, known) for p in item["papers"]]

    async def pause() -> None:
        await ctx.sleep(settings.literature_inter_query_delay_sec)

    desk = LiteratureTools(
        ctx.literature,
        limit=settings.literature_max_results_per_query,
        year_min=year_min,
        pause=pause,
        seeds=given_papers,
    )
    prompt = ctx.prompts.render(
        NAME,
        topic=ctx.topic,
        hypothesis_json=compact_json({k: hypothesis.get(k) for k in _HYPOTHESIS_FIELDS}),
        papers_json=compact_json([paper_view(p) for p in given_papers]),
    )
    result = await ctx.agent(
        f"{NAME}:{hid}",
        system=prompt.system,
        task=prompt.user,
        tools=literature_tools(desk),
        finish=_finish(hid, {p.paper_id for p in given_papers}),
        limits=AgentLimits(max_turns=MAX_TURNS, max_tokens=MAX_TOKENS),
        # The tools keep state outside the trace, so only a finished answer is replayed.
        resume="finished",
    )
    record: dict[str, Any] = {
        "stopped": result.stopped,
        "calls": desk.calls,
        "problems": list(result.problems),
        "fallback": result.output is None,
    }
    if result.output is None:
        return None, record
    answer = result.output
    given_ids = {p.paper_id for p in given_papers}
    row: dict[str, Any] = {"hypothesis_id": hid, **answer.model_dump()}
    row["found"] = [_row(desk.papers[i]) for i in answer.paper_ids if i not in given_ids]
    return row, record


def probing_judge(
    ctx: StageContext,
    chain: Judge,
    *,
    known_rows: list[dict[str, Any]],
    year_min: int,
    record: dict[str, Any],
) -> Judge:
    """A judge that runs the agent per hypothesis and asks ``chain`` about the ones that stopped
    without a verdict. ``record`` receives what each agent did, by hypothesis id."""
    if ctx.agent is None:
        raise StageFailure(
            "LLM_CONFIG", "novelty_probe is on but the stage model cannot call tools"
        )
    known = {str(r["paper_id"]): Paper.from_dict(r) for r in known_rows if r.get("paper_id")}

    async def judge(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]] | None:
        outcomes = await gather_limited(
            [lambda item=item: _probe(ctx, item, known, year_min) for item in items],
            ctx.settings.concurrency,
        )
        verdicts: dict[str, dict[str, Any]] = {}
        stopped: list[dict[str, Any]] = []
        for item, (row, work) in zip(items, outcomes, strict=True):
            hid = str(item["hypothesis"]["id"])
            record[hid] = work
            if row is None:
                stopped.append(item)
            else:
                verdicts[hid] = row
        if stopped:
            fallback = await chain(stopped)
            verdicts.update(fallback or {})
            if fallback is None and not verdicts:
                return None
        return verdicts

    return judge
