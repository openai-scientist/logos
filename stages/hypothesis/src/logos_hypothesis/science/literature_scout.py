"""Stage 4, optional second pass: an agent looks for papers the planned queries missed.

The planned queries have run; their papers are the agent's starting observations. The agent
searches with its own queries, follows references and citations of strong hits, and finishes with
the papers to add. Code checks that each added paper was returned by one of its tools and caps the
number. A stop by limit or error keeps the corpus of the planned queries (R1) and records a warning.
The added papers join the corpus like any other: same dedup, provenance and BibTeX.
"""

from __future__ import annotations

from typing import Any

from logos_engine import AgentLimits, Finish, Trace
from pydantic import BaseModel, Field

from logos_hypothesis.literature.dedup import deduplicate
from logos_hypothesis.literature.models import Paper
from logos_hypothesis.literature.tools import LiteratureTools, paper_view
from logos_hypothesis.pipeline.models import StageContext
from logos_hypothesis.science.agent_tools import SEEN, literature_tools
from logos_hypothesis.science.base import StageFailure, compact_json

NAME = "literature_scout"
MAX_TURNS = 12
MAX_TOKENS = 150_000
#: Best-cited papers of the planned queries that the task shows (the agent may inspect or follow
#: them); more would only fill its context.
SHOWN_PAPERS = 15


class Addition(BaseModel):
    paper_id: str
    why: str


class ScoutAnswer(BaseModel):
    add: list[Addition] = Field(default_factory=list)
    notes: str = ""


def check_answer(answer: ScoutAnswer, seen: set[str], max_add: int) -> list[str]:
    """Problems with the final answer; each rule is also stated in the ``literature_scout``
    prompt."""
    problems: list[str] = []
    if len(answer.add) > max_add:
        problems.append(f"add at most {max_add} papers; you listed {len(answer.add)}")
    ids = [a.paper_id for a in answer.add]
    unknown = sorted({i for i in ids if i not in seen})
    if unknown:
        problems.append(
            f"{', '.join(unknown)} were not returned by search, references or citations in this "
            "run; add only papers a tool returned"
        )
    if len(set(ids)) < len(ids):
        problems.append("each paper may be added once")
    if any(not a.why.strip() for a in answer.add):
        problems.append("every added paper needs a 'why' (one sentence)")
    return problems


def _finish(max_add: int) -> Finish[ScoutAnswer]:
    def check(answer: ScoutAnswer, trace: Trace) -> list[str]:
        return check_answer(answer, trace.seen(SEEN), max_add)

    return Finish(ScoutAnswer, check)


def _query_hits(planned: list[str], per_query: dict[str, dict[str, int]]) -> list[dict[str, Any]]:
    return [{"query": q, "hits": sum(per_query.get(q, {}).values())} for q in planned]


def _found_by(desk: LiteratureTools) -> dict[str, str]:
    """For each paper a tool returned: the first call that returned it."""
    first: dict[str, str] = {}
    for call in desk.calls:
        for paper_id in call["returned"]:
            first.setdefault(paper_id, f"{call['tool']}: {call['argument']}")
    return first


async def run(
    ctx: StageContext,
    *,
    found: list[Paper],
    planned: list[str],
    per_query: dict[str, dict[str, int]],
    year_min: int,
) -> tuple[list[Paper], dict[str, Any], list[str]]:
    """The papers to add, the record of what the agent did, and warnings."""
    if ctx.agent is None:
        raise StageFailure(
            "LLM_CONFIG", "literature_scout is on but the stage model cannot call tools"
        )
    settings = ctx.settings
    max_add = settings.literature_scout_max_add
    corpus, _ = deduplicate(found)
    corpus.sort(key=lambda p: (p.citation_count, p.year), reverse=True)

    async def pause() -> None:
        await ctx.safe_point()
        await ctx.sleep(settings.literature_inter_query_delay_sec)

    desk = LiteratureTools(
        ctx.literature,
        limit=settings.literature_max_results_per_query,
        year_min=year_min,
        pause=pause,
        seeds=corpus,
    )
    tree = ctx.artifacts.read_json(2, "problem_tree.json")
    prompt = ctx.prompts.render(
        NAME,
        topic=ctx.topic,
        sub_questions_json=compact_json(
            [{"id": q["id"], "text": q["text"]} for q in tree["sub_questions"]]
        ),
        queries_json=compact_json(_query_hits(planned, per_query)),
        papers_json=compact_json([paper_view(p) for p in corpus[:SHOWN_PAPERS]]),
        max_add=max_add,
    )
    await ctx.progress("scout", papers=len(corpus))
    result = await ctx.agent(
        NAME,
        system=prompt.system,
        task=prompt.user,
        tools=literature_tools(desk),
        finish=_finish(max_add),
        limits=AgentLimits(max_turns=MAX_TURNS, max_tokens=MAX_TOKENS),
        # The tools keep state outside the trace, so only a finished answer is replayed.
        resume="finished",
    )

    origin = _found_by(desk)
    record: dict[str, Any] = {
        "stopped": result.stopped,
        "calls": desk.calls,
        "added": [],
        "notes": "",
        "problems": list(result.problems),
    }
    warnings: list[str] = []
    added: list[Paper] = []
    if result.output is None:
        warnings.append(
            f"literature scout stopped ({result.stopped}): {'; '.join(result.problems[:2])}; "
            "the papers of the planned queries were kept"
        )
    else:
        record["notes"] = result.output.notes
        for item in result.output.add:
            added.append(desk.papers[item.paper_id])
            record["added"].append(
                {
                    "paper_id": item.paper_id,
                    "why": item.why,
                    "found_by": origin.get(item.paper_id, ""),
                }
            )
    await ctx.progress("scout_done", stopped=result.stopped, added=len(added))
    return added, record, warnings
