"""What the agent of a data Workspace cites, checked by code: an item points to the record, to a
source document or to the researcher's own words, and a quote is found where it says it is. The
words of the researcher are kept as a document, so they are quoted like any other source."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Annotated, Any, Literal

from logos_agent import Refused, Result
from logos_dataset.context import resolve
from logos_dataset.dictionary import add_document
from pydantic import BaseModel, Field
from sqlalchemy import select

from management.workspace.exposure import OPEN
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import core_id, study_reads
from management.workspace.turns import NOW_SAYS

ANSWER = "answer:"
MESSAGE = "message"
ANSWER_SOURCE = "researcher"  # the researcher's answer to a question, kept to be quoted
MESSAGE_SOURCE = "researcher_message"  # what they wrote in a message, kept the same way


class Evidence(BaseModel):
    """What a statement rests on."""

    ref: Annotated[
        str,
        Field(
            description="A run, finding or other id of the record; column:<name>; a document's "
            "sha256; answer:<call_id> of a question the researcher answered here; or message, for "
            "words they wrote, here or in another Workspace of the project."
        ),
    ]
    quote: Annotated[
        str, Field(description="The words, copied exactly: needed for a document and a message.")
    ] = ""


def researcher_words(started: dict[str, Any]) -> str:
    """The researcher's own words that opened a turn (a ``turn.started`` payload): its ``said``,
    never the rest of its text, which may be the platform's (a Run's opening) or the agent's (the
    summary of the turn before). A turn recorded before ``said`` was kept gives the words after
    ``NOW_SAYS``, else none."""
    if "said" in started:
        return str(started["said"] or "")
    text = str(started.get("text") or "")
    return text.split(NOW_SAYS, 1)[1] if NOW_SAYS in text else ""


def open_result(
    context, data: dict[str, Any], refs: Sequence[Any] = (), rows: int | None = None
) -> Result:
    """A result of ids, names, counts and the study's own words. Where the model may not see the
    data it goes as one text the tool answers for, since such a result holds no value of a row."""
    if getattr(context, "scope", None) == OPEN:
        return Result(data, refs=refs, rows=rows)
    text = json.dumps(data, ensure_ascii=False, default=str)
    return Result({"result": text}, refs=refs, words=["result", text], rows=rows)


def card(context, agreeing: str, title: str = "", asks: Sequence[str] = (), **shown: Any) -> Result:
    """What the researcher reads before they decide: what is asked, and what agreeing does.
    Where the data may not be shown, the same in the lines ``asks``, which hold no cell."""
    if getattr(context, "scope", None) == OPEN:
        named = {"card": {"title": title}} if title else {}
        return Result({**shown, **named, "agreeing": agreeing})
    lines = [x for x in (title, *asks) if x]
    return Result({"asks": lines, "agreeing": agreeing},
                  words=["asks", "agreeing", agreeing, *lines])  # fmt: skip


class Citations:
    """``run``: how the toolkit runs work on the core record."""

    def __init__(self, context, run) -> None:
        self.context, self.run = context, run

    async def _records(self, *kinds: str, everywhere: bool = False) -> list[StudyRecord]:
        """The records of these kinds here, the latest first; ``everywhere``: then those of the
        project's other Workspaces, for what the person told one is said to the study."""
        here = StudyRecord.workspace_id == self.context.workspace_id
        async with study_reads(self.context.app_state, self.context.workspace_id) as db:
            return list(
                await db.scalars(
                    select(StudyRecord)
                    .where(
                        StudyRecord.study_id
                        == select(Workspace.project_id)
                        .where(Workspace.id == self.context.workspace_id)
                        .scalar_subquery()
                        if everywhere
                        else here,
                        StudyRecord.kind.in_(kinds),
                    )
                    .order_by(here.desc(), StudyRecord.created_at.desc(), StudyRecord.seq.desc())
                )
            )

    async def _keep(self, name: str, text: str, source: str) -> str:
        doc = await self.run(lambda r: add_document(r, name, text, source))
        return doc.sha256

    async def _answer(self, call_id: str, quote: str) -> dict[str, Any]:
        given = {
            str(p.get("call_id")): str(p["answer"])
            for p in (r.payload or {} for r in await self._records("approval.decided"))
            if p.get("answer") and p.get("response") != "clarify"
        }
        if call_id not in given:
            held = "; ".join(f"answer:{i} ({text[:60]!r})" for i, text in given.items())
            raise Refused(
                f"no answer of the researcher to {call_id}; their answers here: {held or 'none'}; "
                "words they wrote in a message are cited as message with the quote"
            )
        text = given[call_id]
        sha = await self._keep(f"researcher answer {call_id}", text, ANSWER_SOURCE)
        return {"ref": sha, "quote": quote if quote and quote in text else text}

    async def _message(self, quote: str) -> dict[str, Any]:
        """The message, or the answer to a question, that holds the words, checked one by one:
        where a line breaks between two of them is no part of what was said."""
        words = re.compile(r"\s+".join(map(re.escape, quote.split()))) if quote.strip() else None
        said = ("turn.started", "approval.decided")
        for r in await self._records(*said, everywhere=True) if words else ():
            p = r.payload or {}
            if p.get("role") != "assistant":
                continue
            source, name = MESSAGE_SOURCE, f"answer {p.get('call_id')}"
            if r.kind == "turn.started":
                name, text = f"message {p.get('turn_id')}", researcher_words(p)
            elif p.get("response") == "clarify":
                continue
            else:
                text = str(p.get("answer") or "")
                if p.get("response") != "answer":  # an option they chose: the agent worded it
                    source = ANSWER_SOURCE
            # a picked answer is theirs as a whole: part of it may say something else
            if at := (words.search if source == MESSAGE_SOURCE else words.fullmatch)(text.strip()):
                sha = await self._keep(f"researcher {name}", text, source)
                return {"ref": sha, "quote": at[0]}
        raise Refused(
            f"the researcher wrote no message or answer with these words: {quote[:200]!r}; copy "
            "their words word for word, or ask them (ask_researcher)"
        )

    async def one(self, item: Evidence) -> dict[str, Any]:
        """The item as the record keeps it; refused when it points to nothing, or its quote is not
        where it says."""
        ref, quote = item.ref.strip(), item.quote.strip()
        if ref.startswith(ANSWER):
            return await self._answer(ref.removeprefix(ANSWER), quote)
        if ref == MESSAGE:
            return await self._message(quote)
        cited = {"ref": core_id(ref), **({"quote": quote} if quote else {})}
        held = await self.run(lambda r: resolve(r, cited))
        # words with no document to hold them are the agent's own
        return cited if held.get("quote") == quote else {"ref": cited["ref"]}

    async def all(self, items: Sequence[Evidence]) -> list[dict[str, Any]]:
        return [await self.one(item) for item in items]


def said_by_a_source(evidence: Sequence[dict[str, Any]]) -> bool:
    """Whether a document or the researcher says it: only their words carry a quote."""
    return any(item.get("quote") for item in evidence)


#: Who says it, as the agent judges their words: code never reads what a quote means.
RestsOn = Literal["source", "researcher", "assumed"]


def vouched(rests_on: RestsOn, cited: Sequence[dict[str, Any]]) -> bool:
    """Whether somebody says it, by ``rests_on`` alone: words quoted beside an assumption (they do
    not know) confirm nothing. Refused where it names somebody and nothing cited holds words."""
    if rests_on != "assumed" and not said_by_a_source(cited):
        raise Refused(
            "nothing cited says it: quote the document or their words in evidence, or give "
            "rests_on as assumed"
        )
    return rests_on != "assumed"
