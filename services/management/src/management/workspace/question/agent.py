"""The tools of a question Workspace's agent.

The agent reads what the data stage settled, searches the literature, screens studies into source
cards (code checks each quote against the text it came from), names the gaps those cards ground,
and proposes questions and hypotheses. It proposes only: code sets every ceiling and every
hypothesis's look, and a person chooses the main question (a route, never a tool).

Each tool loads the Workspace's record (the data Workspace's lines and its own), runs the question
core and writes what the core appended to the question Workspace.
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

from logos_agent import Option, Refused, Result, ToolSpec, tool
from logos_agent.framing import frame, nonce_for
from logos_agent.questions import Context
from logos_question import cards, data_view, ethics, framing, phases, proposals, review
from logos_question.data_view import ATTRIBUTE, ROW_ORDER
from logos_question.literature import fulltext
from logos_question.literature.models import LiteraturePort
from logos_question.literature.search import build_literature
from logos_question.objects import Decision, FoundPaper, FullText, Gap, Stance, Stopped
from pydantic import BaseModel

from management.workspace import answer_check, objects
from management.workspace import ask as ask_flow
from management.workspace import context as context_engine
from management.workspace.ask import Answered, Asked, AskPlan
from management.workspace.models import Workspace
from management.workspace.phases import PhaseAccess
from management.workspace.question import store
from management.workspace.record import Actor, RecordMoved, object_id, study_reads, study_writes

#: the stances a card may take
STANCES: tuple[str, ...] = Stance.__args__  # type: ignore[attr-defined]
#: The stops the agent may ask the researcher at (``phases``).
STOPS = frozenset(
    {
        phases.GOAL,
        phases.DOMAIN,
        phases.SENSITIVE,
        phases.ETHICS,
        phases.GAP,
        phases.THEORY,
        phases.RIVALS,
        ethics.ETHICS_REVIEW,
        ATTRIBUTE,
        ROW_ORDER,
    }
)


#: Where the question agent looks before it asks what it could find itself.
#: What the agent does with the researcher's own words at a stop.
RECORD_ANSWER = (
    "the researcher answered in their own words: record it with question_record_answer, known "
    "false when they say they do not know (your recommended option then applies as your decision)"
)
SOURCES = (
    "question_read_data: what the data stage settled (meanings, roles, context, findings)",
    "the pinned data handoff (read_input): the meaning of each column with its quoted source, "
    "the findings, the limitations and the constraints the data stage left",
    "question_search_literature, question_lookup_papers, question_read_papers and "
    "question_read_fulltext, and your source cards: what the studies say, quoted",
    "this Workspace's record: the purpose, the decisions at the stops, the questions",
)


@dataclass(frozen=True)
class SearchSettings:
    """The literature search of the question agent: every source it can reach. A source that
    needs a key and has none is built but not asked: the search records it as skipped."""

    literature_timeout_sec: float = 20.0
    literature_max_retries: int = 2
    literature_sources: tuple[str, ...] = ("openalex", "crossref", "arxiv", "semantic_scholar")
    #: a source's whole share of one search call: longer than one request may take, or every
    #: answer is cut before it arrives
    literature_source_wait_sec: float = 30.0
    openalex_email: str = ""
    literature_cache: bool = False
    literature_inter_query_delay_sec: float = 0.0
    literature_published_before: Any = None


def literature_of(app_state) -> LiteraturePort:
    """``app.state.question_literature`` when set (tests), else the open sources."""
    port = getattr(app_state, "question_literature", None)
    if port is None:
        port = app_state.question_literature = build_literature(SearchSettings())
    return port


#: How many papers a search shows at once; the rest are read page by page (question_read_papers).
SHOWN = 30
#: How many characters of a full text one read gives; the rest is read from ``next``.
READ_CHARS = 8000


async def _pdf_text(data: bytes) -> str:
    """A fetched PDF's text, read as the project's documents are (``context.pages_of``)."""
    pages = await asyncio.to_thread(context_engine.pages_of, "pdf", "paper.pdf", data)
    return "\n".join(p.text for p in pages)


async def _fetch_fulltext(url: str) -> str | None:
    return await fulltext.fetch_sections(url, pdf_text=_pdf_text)


def _compact(paper: FoundPaper, code: str, status: str | None = None) -> dict[str, Any]:
    """A found paper as a list shows it: its title framed as text from outside."""
    out = {"id": paper.id, "title": frame(paper.title, code), "year": paper.year,
           "doi": paper.doi, "retracted": paper.retracted,
           "abstract": bool(paper.abstract), "open": bool(paper.oa_url)}  # fmt: skip
    return out if status is None else {**out, "status": status}


def _read(paper: FoundPaper, code: str, status: str) -> dict[str, Any]:
    """A found paper as it is screened: its title and abstract framed (``logos_agent.framing``);
    the checks of a quote read the original, on the record."""
    return {**_compact(paper, code, status), "abstract": frame(paper.abstract, code),
            "type": paper.pub_type}  # fmt: skip


class Screening(BaseModel):
    """One study's screening: kept or set aside by a line of the protocol, why, and for a kept one
    the passage it rests on and its stance."""

    paper_id: str
    included: bool
    criterion: str
    reason: str
    quote: str = ""
    stance: str = ""


def _json(text: str, what: str) -> Any:
    try:
        return json.loads(text or "{}")
    except json.JSONDecodeError as error:
        raise Refused(f"{what} is not JSON: {error.msg}") from error


def _strings(value: Any) -> list[str]:
    """Every text a stored object holds, its keys aside."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list | tuple):
        return [s for v in value for s in _strings(v)]
    return []


async def _answer_holds(context, actor: Actor, items: list[Any]) -> None:
    """Evidence against an answer holds when its quote is found word for word in a project
    document or in a pinned input (the data stage's handoff)."""
    for item in items:
        ref = str(item.get("ref") or "") if isinstance(item, dict) else ""
        quote = answer_check.plain(item.get("quote") or "") if isinstance(item, dict) else ""
        if not ref or not quote:
            raise Refused(f"evidence is a ref with a quote copied word for word: {item}")
        if ref.startswith(context_engine.DOC):
            text = await context_engine.document_text(context.app_state, context.workspace_id, ref)
        else:
            async with study_reads(context.app_state, context.workspace_id) as db:
                pinned = [i for i in await objects.active_inputs(db, context.workspace_id)
                          if i.object_id == ref]  # fmt: skip
                if not pinned:
                    raise Refused(f"{ref} is neither a document nor a pinned input")
                row = await objects.creation(db, context.study_id, ref, pinned[-1].version)
            text = "\n".join(_strings((row.payload or {}).get("data", {})))
        if quote not in answer_check.plain(text):
            raise Refused(f"the quote is not in {ref} word for word")


def _answer_tools(context, actor: Actor) -> list[ToolSpec]:
    from management.workspace.turns import read_input_tool  # it reads the kinds, this one too

    return [*context_engine.context_toolkit(context), read_input_tool(context)]


#: What the critic of a question Workspace reads to check an answer of fact.
ANSWER_CHECK = answer_check.Checker(
    against="the project's documents (context_index, context_read, context_search) and the data "
    "stage's pinned handoff (read_input): the meaning of each column with its quoted source, the "
    "findings, the limitations and the constraints",
    evidence='{"ref": <document id, doc:...>, "quote": <word for word>} or {"ref": <pinned input '
    'id>, "quote": <word for word>}',
    tools=_answer_tools,
    holds=_answer_holds,
)


def phase_access(app_state, workspace: Workspace, actor: Actor) -> PhaseAccess:
    """How the platform's phase service reaches the question Workspace's record: with the data
    stage's readiness and the context map, and on a write the flush of what it appended."""

    async def run(work, *, write: bool):
        async with study_reads(app_state, workspace.id) as db:
            data_ws = await store.data_workspace(db, workspace)
        readiness = await store.readiness_of(app_state, data_ws, actor)
        mapped = await context_engine.view(app_state, workspace.id)
        async with (study_writes if write else study_reads)(app_state, workspace.id) as db:
            record = await store.load(db, workspace)
            data = data_view.read(record, readiness, record.facts)
            result = work(record, phases.rows(record, data, mapped))
            if write:
                await store.flush(db, workspace, record, actor)
            return result

    async def note() -> str | None:
        return await answer_check.open_text(app_state, workspace.id)

    return PhaseAccess(run, note=note)


def question_toolkit(context) -> list[ToolSpec]:
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")
    by = f"agent:{context.role}"

    async def run(work) -> tuple[Any, list[dict[str, Any]]]:
        """Run ``work(record, data)`` on the record, with the data stage's readiness; a refusal of
        the core goes back to the agent."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            data_ws = await store.data_workspace(db, workspace)
        readiness = await store.readiness_of(context.app_state, data_ws, actor)
        async with study_writes(context.app_state, context.workspace_id) as db:
            record = await store.load(db, workspace)
            try:
                result = work(record, data_view.read(record, readiness, record.facts))
            except ValueError as error:
                raise Refused(str(error)) from error
            try:
                refs = await store.flush(db, workspace, record, actor)
            except RecordMoved as error:
                raise Refused(str(error)) from error
            return result, refs

    def ref(item) -> dict[str, Any]:
        return objects.ref(store.object_kind(item), object_id(item.id, context.workspace_id), 1)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Read the settled data")
    async def question_read_data() -> Result:
        """What the data stage settled: the data version, its columns and their confirmed roles,
        whether a person confirmed the domain, the looks at the outcome so far, and the questions
        the data stage left, what its checks found (``issues``: carry them as limitations, never
        build a question on a column they make unusable) and the checks it skipped for want of an
        outcome. Read it first: a question names only these columns. When the domain is not
        confirmed, ask the researcher before proposing anything but a describe, explore or
        structure question."""

        def work(record, data):
            return {
                "version": data.version,
                "readiness": data.readiness,
                "constraints": list(data.constraints),
                "columns": sorted(data.columns),
                "roles": data.roles,
                "confirmed": data.confirmed,
                "domain": data.domain,
                "domain_known": data.domain_known,
                "looks": len(data.looks),
                "candidates": [c.text for c in data.candidates],
                "issues": [
                    {"kind": i.kind, "columns": list(i.columns), "counts": i.counts}
                    for i in data.issues
                ],
                "skipped_checks": sorted(data.skipped),
                "row_order_verified": data.order_verified,
                "phase": phases.PLAN.current(record),
            }

        found, _ = await run(work)
        return Result(found)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Sketch a causal graph")
    async def question_draw_dag(question_id: str, edges_json: str) -> Result:
        """For an effect question: its causal graph (DAG) as a JSON list of arrows
        ``{"cause", "effect", "source"}``, ``source`` a kept card id or null when no study backs
        the arrow yet. Name confounders, mediators and colliders; the graph must be acyclic."""
        edges = _json(edges_json, "edges_json")
        if not isinstance(edges, list):
            raise Refused("edges_json is a list of arrows")
        made, refs = await run(
            lambda r, _d: framing.draw(r, proposals.find(r, question_id), edges, by=by)
        )
        return Result(
            {"sketch": made.id, "edges": len(made.edges), "unsourced": framing.unsourced(made)},
            refs=refs or [ref(made)],
        )

    @tool(reads_outcome=False, changes_data=False, decision=True, title="Stop the question stage")
    async def question_stop(reason: str, needs: list[str]) -> Result:
        """End the stage without a question, once the researcher agrees: the data cannot answer
        what they care about (``reason``), and what would let it (``needs``, sent back to the data
        stage). A valid result, handed on as such; the researcher approves this call, so do not
        ask them first whether to stop. Choosing a main question later replaces it."""
        made, refs = await run(
            lambda r, _d: r.append(Stopped(why=reason, needs=list(needs), by=str(context.user_id)))
        )
        return Result({"stopped": made.id}, refs=refs or [ref(made)])

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Record the purpose")
    async def question_write_purpose(use: str, if_a: str, if_b: str, users: str = "") -> Result:
        """Record, in the researcher's own words from their answer at the goal stop, what the
        answer is for (``use``, for ``users``) and what answer A and answer B each lead to. Write
        it once the researcher has said it; never invent it. Same action for A and B is kept
        and shown as a warning."""
        made, refs = await run(
            lambda r, _d: framing.write_purpose(
                r, use=use, if_a=if_a, if_b=if_b, users=users, by=by
            )
        )
        return Result(
            {"purpose": made.id, "same_action": made.same_action},
            refs=refs or [ref(made)],
        )

    async def look(work) -> Any:
        """Read ``work(record)`` on the Workspace's record, writing nothing."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            return work(await store.load(db, workspace))

    code = nonce_for(None, str(context.workspace_id))

    async def logged(report, queries: list[str]) -> dict[str, Any]:
        """Put a search's papers on the record with its log, and say what it found."""
        records = [cards.found_paper(p) for p in report.papers]
        hits = sum(stats.papers for stats in report.per_source.values())

        def work(record, _data):
            seen = set(review.found(record))
            review.log_search(
                record, queries=queries, found=max(hits, len(records)), records=records,
                errors=report.errors, by=by, sources=sorted(report.per_source),
            )  # fmt: skip
            return [r for r in records if r.id not in seen]

        new, _ = await run(work)
        return {
            "found": len(records),
            "new": len(new),
            "papers": [_compact(p, code) for p in new[:SHOWN]],
            "more": max(len(new) - SHOWN, 0),
            "errors": report.errors,
        }

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Search the literature",
    )
    async def question_search_literature(queries: list[str], limit: int = 10) -> Result:
        """Search the open literature for ``queries`` (one idea each, in English). Every paper
        found goes on the record with the search's log, so each keeps a status (not screened until
        you screen it) and code counts the review's flow. ``limit``: papers per query from each
        source, as many as the question needs; a source answers up to its own maximum. Returns the
        papers new to this review (id, title, year, doi, open: an open copy whose full text
        question_read_fulltext reads), the first ones listed; read them with
        their abstracts, page by page, with question_read_papers. Titles come framed as text from
        outside."""
        if not queries:
            raise Refused("name at least one query")
        report = await literature_of(context.app_state).search(list(queries), limit=max(1, limit))
        out = await logged(report, list(queries))
        return Result(out)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Follow the citations of studies",
    )
    async def question_follow_citations(
        paper_ids: list[str], directions: list[str], limit: int = 20
    ) -> Result:
        """Follow citations from studies the review found (snowballing): ``references`` gives the
        papers they cite, ``cited_by`` the later papers that cite them. ``paper_ids``: found
        papers, each with a DOI. The papers go on the record like a search's, and the requests are
        logged as searches (``references:<id>``, ``cited_by:<id>``)."""
        wrong = sorted(set(directions) - {"references", "cited_by"})
        if not directions or wrong:
            raise Refused("directions are references, cited_by or both")
        found = await look(review.found)
        unknown = [i for i in paper_ids if i not in found]
        if not paper_ids or unknown:
            raise Refused(f"no paper {unknown or paper_ids} in this Workspace's searches")
        seeds = [(i, found[i].doi) for i in paper_ids if found[i].doi]
        if not seeds:
            raise Refused("none of these papers has a DOI to follow")
        chase = getattr(literature_of(context.app_state), "chase", None)
        if chase is None:
            raise Refused("no source of this review can follow citations")
        report = await chase(seeds, list(directions), limit=max(1, limit))
        out = await logged(report, [f"{d}:{i}" for i, _ in seeds for d in directions])
        return Result(out)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Read the papers found",
    )
    async def question_read_papers(
        status: Literal["not_screened", "included", "excluded", "all"] = "not_screened",
        offset: int = 0,
        limit: int = 20,
        ids: list[str] | None = None,
    ) -> Result:
        """Read the papers the review found, with their abstracts, to screen them: by ``status``
        (not_screened first), a page at a time (``offset``, ``limit``), or the papers ``ids``.
        ``counts``: how many papers have each status. Titles and abstracts come framed."""

        def work(record):
            return review.found(record), review.statuses(record)

        found, status_of = await look(work)
        if ids:
            unknown = [i for i in ids if i not in found]
            if unknown:
                raise Refused(f"no paper {unknown} in this Workspace's searches")
            chosen = [found[i] for i in ids]
        else:
            chosen = [p for i, p in found.items() if status in ("all", status_of[i])]
            chosen = chosen[max(0, offset) : max(0, offset) + max(1, min(limit, 50))]
        counts = dict(sorted(Counter(status_of.values()).items()))
        papers = [_read(p, code, status_of[p.id]) for p in chosen]
        return Result({"papers": papers, "counts": counts, "total": len(found)})

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Look up papers by DOI",
    )
    async def question_lookup_papers(dois: list[str]) -> Result:
        """Look up papers by their DOIs: the papers the researcher named first (the Research
        Intake), a study a document cites, a key study you know by its DOI. Each one found goes on
        the record like a search's (logged as ``doi:<doi>``), so it is screened like any other; a
        DOI no source holds is listed in ``errors``. Never cite a study you did not look up."""
        wanted = [d.strip() for d in dois if d.strip()]
        if not wanted:
            raise Refused("name at least one DOI")
        report = await literature_of(context.app_state).lookup(wanted)
        out = await logged(report, [f"doi:{d}" for d in wanted])
        return Result(out)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Read the full text of a paper",
    )
    async def question_read_fulltext(paper_id: str, start: int = 0) -> Result:
        """Read the methods and results of a found paper's open-access full text, to judge what
        the study did and found beyond its abstract and to quote it. The text is fetched once
        from the address its source gave, only from open-access hosts, and kept on the record, so
        a quote of it is checked by code; read on from ``next``. A paper with no readable open
        copy (none, a PDF, another host) is refused: ask the researcher to paste the text. The
        text is framed as text from outside."""
        found, read = await look(lambda r: (review.found(r), review.full_texts(r)))
        paper = found.get(paper_id)
        if paper is None:
            raise Refused(f"no paper {paper_id} in this Workspace's searches")
        kept = read.get(paper_id)
        if kept is None:
            if not paper.oa_url:
                raise Refused("its source gives no open-access copy: ask the researcher for it")
            fetch = getattr(context.app_state, "question_fulltext", None) or _fetch_fulltext
            text = await fetch(paper.oa_url)
            if not text:
                raise Refused(
                    "the open copy could not be read (a host that is not an open-access one, a "
                    "scanned PDF, or no methods or results): ask the researcher to paste the text"
                )
            made = FullText(paper=paper_id, url=paper.oa_url, text=text, by=by)
            kept, _ = await run(lambda r, _d: r.append(made))
        begin = max(0, start)
        part = kept.text[begin : begin + READ_CHARS]
        rest = begin + len(part)
        return Result(
            {"text": frame(part, code), "url": kept.url, "total": len(kept.text),
             "next": rest if rest < len(kept.text) else None},
        )  # fmt: skip

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Screen studies")
    async def question_screen(studies: list[Screening]) -> Result:
        """Screen papers the review found into source cards, one or many at once: each kept or set
        aside by a line of the protocol (``criterion``, copied from its include or exclude list),
        and why. Write the protocol first with question_write_protocol. To be cited, a kept card
        needs ``quote``: a passage copied word for word from its abstract or from the full text you
        read (question_read_fulltext); code checks it (for a paper without an abstract, against
        the abstract its DOI registers), and a quote it cannot find leaves the card uncitable. A
        retracted paper is set aside whatever you say.
        ``stance``: whether the study supports the answer the question expects, goes against it,
        both (mixed) or neither (neutral), read from its quote; keep the good studies that go
        against it too. Screening a paper again replaces its card. A study refused (unknown id, a
        criterion not in the protocol) is listed with why; the others are screened."""
        if not studies:
            raise Refused("name at least one study to screen")
        found, read = await look(lambda r: (review.found(r), review.full_texts(r)))
        registered = getattr(literature_of(context.app_state), "registered", None)
        made: list[tuple[Screening, Any]] = []
        refused: list[dict[str, str]] = []
        for study in studies:
            paper = found.get(study.paper_id)
            if paper is None:
                refused.append({"paper_id": study.paper_id, "why": "not found by a search"})
                continue
            if study.stance not in STANCES:
                refused.append({"paper_id": study.paper_id,
                                "why": f"stance is one of {list(STANCES)}"})  # fmt: skip
                continue
            text = None if paper.id not in read else f"{paper.abstract}\n\n{read[paper.id].text}"
            if study.included and paper.doi and registered is not None:
                # a cited card carries the title its DOI resolves to, and a paper without an
                # abstract is checked against the one its DOI registers
                known = await registered(paper.doi)
                if known is not None and known.title.strip() and known.title != paper.title:
                    paper = paper.model_copy(update={"title": known.title})
                if known is not None and not paper.abstract and known.abstract:
                    text = f"{known.abstract}\n\n{text or ''}".strip()
            made.append((study, cards.card(
                paper, included=study.included, reason=study.reason, by=by, quote=study.quote,
                criterion=study.criterion, stance=study.stance, text=text,
            )))  # fmt: skip

        def work(record, _data):
            out = []
            for study, card in made:
                try:
                    out.append(review.screen(record, card))
                except ValueError as error:
                    refused.append({"paper_id": study.paper_id, "why": str(error)})
            return out

        screened, refs = await run(work)
        return Result(
            {"cards": [{"card": c.id, "paper": c.paper, "included": c.included,
                        "quote_checked": c.quote_checked} for c in screened],
             "refused": refused},
            refs=refs or [ref(c) for c in screened],
        )  # fmt: skip

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Write the screening criteria",
    )
    async def question_write_protocol(
        include: list[str],
        exclude: list[str] | None = None,
        queries: list[str] | None = None,
        reason: str = "",
        review_kind: Literal["scoping", "rapid", "systematic", ""] = "",
        review_reason: str = "",
    ) -> Result:
        """Write the review's criteria before screening any study: what a study must be to be
        kept (``include``), what sets it aside (``exclude``), and the ``queries``. Say which kind
        of review the purpose calls for (``review_kind``: scoping, rapid or systematic) and why
        (``review_reason``). Once studies were screened, a change keeps the old version and needs
        ``reason``. Show the criteria to the researcher; they may change them."""
        made, refs = await run(
            lambda r, _d: review.write_protocol(
                r, include=list(include), exclude=list(exclude or []),
                queries=list(queries or []), by=by, reason=reason, kind=review_kind,
                kind_why=review_reason,
            )
        )  # fmt: skip
        return Result(
            {"protocol": made.id, "version": made.version},
            refs=refs or [ref(made)],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Appraise a study")
    async def question_appraise_source(
        card: str, design: str, risk_of_bias: str, applies: str, reason: str
    ) -> Result:
        """Propose how far a kept study can be trusted and carried over: its ``design``, its
        ``risk_of_bias`` (low, some concerns, high, unclear, in the words of RoB 2 or ROBINS-I),
        whether it ``applies`` to this data (yes, partly, no, unclear) and the ``reason``
        (``why`` is the runtime's own word for a call, never a tool's argument). A person
        confirms it; a study from another setting frames the question, it does not lend its
        numbers."""
        made, refs = await run(
            lambda r, _d: review.appraise(
                r, card=card, by=by, design=design, risk_of_bias=risk_of_bias, applies=applies,
                why=reason,
            )
        )  # fmt: skip
        return Result(
            {"appraisal": made.id, "confirmed": made.confirmed_by is not None},
            refs=refs or [ref(made)],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Record a gap")
    async def question_add_gap(kind: str, text: str, sources: list[str], scope: str = "") -> Result:
        """Name what the literature has not answered. ``kind``: context, conflict, method,
        measurement or new. ``sources``: the ids of the cards it rests on, each kept with a
        checked quote; a ``new`` gap cites the cards screened in the search that found nothing.
        ``scope``: the sources searched and up to when, so the gap claims only "not found within
        this scope"; a gap without it stays open in the synthesis phase."""

        def work(record, _data):
            gap = Gap(
                kind=kind, text=text, scope=scope.strip(), proposed_by=by, based_on=list(sources)
            )
            if problems := cards.gap_problems(gap, record):
                raise ValueError("; ".join(problems))
            return record.append(gap)

        made, refs = await run(work)
        return Result({"gap": made.id}, refs=refs or [ref(made)])

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Propose a question")
    async def question_propose(
        text: str,
        kind: str,
        family: str,
        why_it_matters: str = "",
        targets_json: str = "{}",
        unit: str = "",
        population: str = "",
        done_when: str = "",
    ) -> Result:
        """Propose a question for the researcher to choose from. ``family``: describe, monitor,
        measure, explore, structure, compare, associate, predict, effect or other.
        ``targets_json``: the columns by role, e.g. {"outcome": ["y"], "exposure": ["pdays"]}.
        ``done_when``: what answer settles the question (its completion criteria), in plain
        words; a question without it stays open in the question phase. Code sets the ceiling of
        the claim and refuses a question the data cannot carry; it
        tells you why. Propose, never choose: the researcher picks the main question."""
        targets = _json(targets_json, "targets_json")

        def work(record, data):
            return proposals.new_question(
                record,
                data,
                text=text,
                source="agent",
                why_it_matters=why_it_matters,
                kind=kind,
                family=family,
                unit=unit,
                population=population,
                targets=targets,
                done_when=done_when,
                proposed_by=by,
            )

        made, refs = await run(work)
        return Result(
            {"question": made.id, "ceiling": made.ceiling, "why_not_higher": made.ceiling_reasons},
            refs=refs or [ref(made)],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Propose a hypothesis")
    async def question_propose_hypothesis(
        question_id: str,
        form: Literal["effect", "performance", "structure", "equivalence"],
        statement: str,
        theory: str,
        theory_grounds: list[str],
        mechanism: str,
        prediction: str = "",
        refuted_if: str = "",
        secondary: list[str] | None = None,
        columns_json: str = "{}",
        sesoi_json: str = "",
        reasoning: list[str] | None = None,
        grounds: list[str] | None = None,
        rival: bool = False,
        rival_prediction: str = "",
    ) -> Result:
        """Propose a hypothesis for a question whose family takes them (describe takes none), as
        the last link of a chain. ``form``: effect (a factor changes the outcome), performance
        (a model predicts at least this well), structure (the data holds these groups or this
        shape) or equivalence (two things differ by less than what matters).
        ``theory`` with ``theory_grounds`` (ids of kept cards with a
        checked quote), the ``mechanism`` here, and ``secondary`` predictions nobody looked at.
        ``prediction`` (one of "> 0", "< 0", "!= 0", "≈ 0") on the pair of columns of the
        question's family: code then writes what would refute it, so leave ``refuted_if`` out;
        without a pair, state ``refuted_if`` in words. ``sesoi_json``: {"value", "metric",
        "source"} only when the researcher gave the smallest effect that matters to the decision;
        never invent one. ``rival``: a rival explanation, with ``rival_prediction`` saying how
        its prediction differs. Code computes whether it is stated before or after its columns
        were looked at."""
        columns = _json(columns_json, "columns_json")
        sesoi = _json(sesoi_json, "sesoi_json") if sesoi_json else None
        chain = {
            "theory": theory,
            "theory_grounds": list(theory_grounds),
            "mechanism": mechanism,
            "secondary": list(secondary or []),
        }
        optional = {
            k: v
            for k, v in (("prediction", prediction), ("refuted_if", refuted_if), ("sesoi", sesoi))
            if v
        }

        def work(record, data):
            return proposals.new_hypothesis(
                record,
                data,
                question_id=question_id,
                form=form,
                reasoning=list(reasoning or []),
                statement=statement,
                chain=chain,
                rival=rival,
                rival_prediction=rival_prediction,
                columns=columns,
                grounds=list(grounds or []),
                proposed_by=by,
                **optional,
            )

        made, refs = await run(work)
        return Result(
            {
                "hypothesis": made.id,
                "look": made.look,
                "looked": made.looked,
                "refuted_if": made.refuted_if,
            },
            refs=refs or [ref(made)],
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Name threats and rivals")
    async def question_name_threats(
        question_id: str, threats: list[str], rivals: list[str] | None = None
    ) -> Result:
        """For a compare, associate or effect question: what else could explain its answer
        (confounders, selection, reverse direction, measurement) and the rival theories. Then ask
        the researcher to review them (stop ``rivals``)."""
        made, refs = await run(
            lambda r, d: proposals.name_threats(
                r, d, question_id, list(threats), list(rivals or [])
            )
        )
        return Result(
            {"question": made.id, "threats": made.threats, "rivals": made.rivals},
            refs=refs or [ref(made)],
        )

    async def _decided(asked: Asked, made: Answered) -> None:
        """An answer at a stop is a decision of the question core: a method the agent chose or
        the researcher's choice. Their own words (Other) wait for the agent to read them
        (``question_record_answer``): code does not guess whether they mean "I don't know". A
        question asked back or put off decides nothing yet."""
        if made.response == "answer":
            made.data |= {"next": RECORD_ANSWER}
            return
        if made.response not in ("method", "choose"):
            return
        decision = Decision(
            stop=asked.extra["stop"],
            subject=asked.extra["subject"],
            choice=made.text,
            reason=asked.question,
            known=True,
            by=by if made.response == "method" else str(context_of_tool.user_id),
        )
        saved, refs = await run(lambda r, _d: r.append(decision))
        made.data |= {"answer": saved.choice, "known": True, "decision": saved.id}
        made.refs = refs or [ref(saved)]

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Record your answer",
    )
    async def question_record_answer(question: str, stop: str, subject: str, known: bool) -> Result:
        """``question``: the text of your question as you asked it (never their answer).
        Record the researcher's answer in their own words (Other) to ``question`` as the
        decision at ``stop`` on ``subject``. ``known``: false when they say they do not know or the
        documents do not say; the recommended option of the question then applies as your
        decision, kept as not known. True: their words stand as their decision."""
        if stop not in STOPS:
            raise Refused(f"stop is one of {sorted(STOPS)}")
        given = await ask_flow.own_words(context.app_state, context.workspace_id, question)
        if given is None:
            raise Refused("the researcher has not answered this question in their own words")
        words, arguments = given
        choice = words if known else ask_flow.recommended_of(arguments)
        if not choice:
            raise Refused("the question had no recommended option to apply")
        decision = Decision(
            stop=stop, subject=subject, choice=choice, reason=question, known=known,
            by=str(context.user_id) if known else by,
        )  # fmt: skip
        saved, refs = await run(lambda r, _d: r.append(decision))
        return Result(
            {"decision": saved.id, "known": known, "answer": saved.choice},
            refs=refs or [ref(saved)],
        )

    plan = AskPlan(sources=SOURCES, after=_decided, check=ANSWER_CHECK)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["published"],
        title="Hand the study on",
    )
    async def question_request_handoff(summary: str) -> Result:
        """Ask the researcher to hand the study on to experiment design, in the handoff phase.
        ``summary``: in plain words, what is handed (the main question and its hypotheses, or
        the stop and its reason) and the limits it carries; the researcher reads it on the card.
        On approval the platform publishes the package as the researcher does: an objection of
        the review still open goes in as a limitation, a study changed since the review says so,
        and a claim on a quote code did not find, or a column known only after the outcome used
        as its cause or predictor, refuses it with why. Once it is published the handoff is done:
        end the turn with a short summary of what was handed and its limits, from this result."""
        from management.core.errors import APIError
        from management.workspace import runs
        from management.workspace.question.routes import publish_handoff

        if not summary.strip():
            raise Refused("say what is handed and the limits it carries")
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            data_ws = await store.data_workspace(db, workspace)
            run = await runs.open_run(db, context.workspace_id)
        if run is None:
            raise Refused("no Run is open: the researcher starts one to hand the study on")
        readiness = await store.readiness_of(context.app_state, data_ws, actor)
        # the researcher who approved the card is the one who hands on
        person = Actor("user", context.user_id, None)
        async with study_writes(context.app_state, context.workspace_id) as db:
            record = await store.load(db, workspace, capture_data_handoff=True)
            handed = phases.handed_of(record)
            if handed is not None and handed.run_id == str(run.id):
                raise Refused("the study is already handed on in this Run: end the turn")
            try:
                made = publish_handoff(record, readiness, by=str(context.user_id),
                                       restatement=summary, run_id=str(run.id))  # fmt: skip
                refs = await store.flush(db, workspace, record, person)
            except APIError as error:
                raise Refused(error.message) from error
            except RecordMoved as error:
                raise Refused(str(error)) from error
        document = made.document or {}
        return Result(
            {"published": made.id, "outcome": document.get("outcome"),
             "limitations": document.get("limitations", [])},
            refs=refs or [ref(made)], words=["published"],
        )  # fmt: skip

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        asks=ask_flow.asks_for(context.app_state, context.workspace_id, plan),
        waits=ask_flow.waits,
        title="Ask you",
    )
    async def ask_researcher(
        stop: str,
        subject: str,
        question: str,
        kind: Literal["self_answerable", "method", "fact", "value"],
        context: Context,
        options: list[Option],
        explanation: str,
        scope: list[str] | None = None,
        blocks: list[str] | None = None,
        detail: str | None = None,
        follows_check: str | None = None,
    ) -> Result:
        """Ask the researcher at a stop of the stage, in plain words for someone new to research:
        ``stop`` is goal (what the answer is for), domain (what the data is about, when it is not
        confirmed), sensitive ("yes" or "no": sensitive data or a vulnerable group), ethics (one
        of the five checklist items as ``subject``: purpose, identify, harm, overreach,
        transparency), ethics_review (the checklist again before the handoff), attribute (a
        column nobody can change, as ``subject``), gap (which gap is worth the study), theory or
        rivals. ``kind``: self_answerable (refused: look it up), method (you choose, as the
        recommended option; it does not wait, the researcher may change it), fact or value
        (options with their consequences, one recommended: the safe default). ``scope``: what the
        question is about; ``blocks``: the tools that wait if it is put off; ``detail``: the
        question explained in plain words (what is asked, why it matters, what each option
        changes), short. The researcher may answer in their own words, "I don't know" too: record
        it with ``question_record_answer``; not knowing is kept as not known, never as an answer
        you invent. An answer of fact is checked by the independent critic against the documents
        and the data stage's handoff; when your instructions say it found the answer at odds with
        them, ask again in new words about the context, showing its evidence, with
        ``follows_check`` set to that check's id. Never change their answer yourself."""
        if stop not in STOPS:
            raise Refused(f"stop is one of {sorted(STOPS)}")
        asked = Asked(
            question, kind, context, options, explanation, list(scope or []), list(blocks or []),
            detail, follows_check, extra={"stop": stop, "subject": subject},
        )  # fmt: skip
        made = await ask_flow.ask(context_of_tool, plan, asked)
        return Result(made.data, refs=made.refs)

    context_of_tool = context

    return [
        ask_researcher,
        question_record_answer,
        question_name_threats,
        question_draw_dag,
        question_write_purpose,
        question_stop,
        question_request_handoff,
        question_read_data,
        question_search_literature,
        question_follow_citations,
        question_read_papers,
        question_lookup_papers,
        question_read_fulltext,
        question_screen,
        question_write_protocol,
        question_appraise_source,
        question_add_gap,
        question_propose,
        question_propose_hypothesis,
    ]
