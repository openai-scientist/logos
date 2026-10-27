"""The literature actions as tools for ``logos_engine.run_agent``.

Both literature agents (the scout and the novelty probe) use this set. A tool records the ids it
returns with ``observe``, so a finish check can accept only papers the agent really saw. The
papers themselves go into the trace too: ``restore_desk`` rebuilds a resumed agent's desk.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from logos_engine import RunContext, Tool, Trace, observe
from pydantic import BaseModel, Field

from logos_hypothesis.literature.models import Paper
from logos_hypothesis.literature.tools import MAX_QUERY_CHARS, MAX_RESULTS, LiteratureTools

#: The ``observe`` key of the paper ids that tools returned.
SEEN = "papers"
_PAPERS = "papers.data"  # each returned paper as JSON
_ERRORS = "papers.source_errors"  # per call: how many sources failed


class SearchArgs(BaseModel):
    query: str = Field(description="A few keywords, not a sentence", max_length=MAX_QUERY_CHARS)


class PaperArgs(BaseModel):
    paper_id: str = Field(description="A paper_id from an earlier result")


def _seen(desk: LiteratureTools, result: dict[str, Any]) -> dict[str, Any]:
    ids = [p["paper_id"] for p in result["papers"]]
    observe(SEEN, ids)
    observe(_PAPERS, (json.dumps(desk.papers[i].to_dict(), sort_keys=True) for i in ids))
    observe(_ERRORS, [str(desk.calls[-1].get("source_errors", 0))])
    return result


def restore_desk(desk: LiteratureTools) -> Callable[[Trace], None]:
    """What a resumed agent's desk learned in an earlier process, from the agent's trace."""

    def restore(trace: Trace) -> None:
        for value in sorted(trace.seen(_PAPERS)):
            paper = Paper.from_dict(json.loads(value))
            desk.papers.setdefault(paper.paper_id, paper)
        for call in trace.calls:
            if not call.ok or call.tool not in _DESK_TOOLS:
                continue
            if call.tool == "inspect":
                desk.calls.append(
                    {"tool": "inspect", "argument": call.args["paper_id"], "returned": []}
                )
                continue
            query = " ".join(str(call.args.get("query", "")).split())
            desk.calls.append(
                {
                    "tool": call.tool,
                    "argument": query if call.tool == "search" else call.args["paper_id"],
                    "returned": list(call.observed.get(SEEN, [])),
                    "source_errors": int((call.observed.get(_ERRORS) or ["0"])[0]),
                }
            )

    return restore


_DESK_TOOLS = ("search", "references", "citations", "inspect")


def literature_tools(desk: LiteratureTools) -> list[Tool[Any]]:
    async def search(_: RunContext, args: SearchArgs) -> Any:
        return _seen(desk, await desk.search(args.query))

    async def references(_: RunContext, args: PaperArgs) -> Any:
        return _seen(desk, await desk.references(args.paper_id))

    async def citations(_: RunContext, args: PaperArgs) -> Any:
        return _seen(desk, await desk.citations(args.paper_id))

    async def inspect(_: RunContext, args: PaperArgs) -> Any:
        return await desk.inspect(args.paper_id)

    shown = f"At most {MAX_RESULTS} papers, best cited first, each with the start of its abstract."
    return [
        Tool(
            "search",
            f"Search OpenAlex, Semantic Scholar and arXiv by keywords. {shown}",
            SearchArgs,
            search,
        ),
        Tool(
            "references",
            f"The works a paper cites. {shown}",
            PaperArgs,
            references,
        ),
        Tool(
            "citations",
            f"The works that cite a paper. {shown}",
            PaperArgs,
            citations,
        ),
        Tool(
            "inspect",
            "Title, year, venue and the abstract (up to 1500 characters) of a paper you have seen.",
            PaperArgs,
            inspect,
        ),
    ]
