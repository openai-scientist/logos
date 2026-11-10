"""Test doubles for the coding-agent rival: a model that follows a script and a literature search
that returns fixed papers. Nothing here is used by code under ``src/``."""

from __future__ import annotations

from collections.abc import Sequence

from logos_hypothesis.literature.models import Paper, SearchReport

from logos_eval.prompt_arm import Reply


class ScriptedModel:
    """Answers with the next scripted text, each costing ``tokens``. Records every call.

    A model asked for more replies than were scripted fails the test loudly."""

    def __init__(self, replies: Sequence[str], *, tokens: int = 100) -> None:
        self._replies = list(replies)
        self._tokens = tokens
        self.calls: list[list[dict[str, str]]] = []

    async def __call__(self, messages: Sequence[dict[str, str]]) -> Reply:
        self.calls.append([dict(m) for m in messages])
        if len(self.calls) > len(self._replies):
            raise AssertionError("the scripted model was asked for more replies than it has")
        return Reply(self._replies[len(self.calls) - 1], self._tokens)


class FakeLiterature:
    def __init__(self, papers: Sequence[Paper] = ()) -> None:
        self._papers = list(papers)
        self.queries: list[list[str]] = []

    async def search(self, queries: list[str], *, limit: int) -> SearchReport:
        self.queries.append(queries)
        return SearchReport(papers=self._papers[:limit])


def paper(title: str, doi: str) -> Paper:
    return Paper(paper_id=f"p-{doi}", title=title, year=2020, abstract="an abstract", doi=doi)
