"""The literature actions as tools for ``logos_engine.run_agent``.

Both literature agents (the scout and the novelty probe) use this set. A tool records the ids it
returns with ``observe``, so a finish check can accept only papers the agent really saw.
"""

from __future__ import annotations

from typing import Any

from logos_engine import RunContext, Tool, observe
from pydantic import BaseModel, Field

from logos_hypothesis.literature.tools import MAX_QUERY_CHARS, MAX_RESULTS, LiteratureTools

#: The ``observe`` key of the paper ids that tools returned.
SEEN = "papers"


class SearchArgs(BaseModel):
    query: str = Field(description="A few keywords, not a sentence", max_length=MAX_QUERY_CHARS)


class PaperArgs(BaseModel):
    paper_id: str = Field(description="A paper_id from an earlier result")


def _seen(result: dict[str, Any]) -> dict[str, Any]:
    observe(SEEN, (p["paper_id"] for p in result["papers"]))
    return result


def literature_tools(desk: LiteratureTools) -> list[Tool[Any]]:
    async def search(_: RunContext, args: SearchArgs) -> Any:
        return _seen(await desk.search(args.query))

    async def references(_: RunContext, args: PaperArgs) -> Any:
        return _seen(await desk.references(args.paper_id))

    async def citations(_: RunContext, args: PaperArgs) -> Any:
        return _seen(await desk.citations(args.paper_id))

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
