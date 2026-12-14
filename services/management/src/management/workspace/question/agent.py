"""The tools of a question Workspace's agent.

The agent reads what the data stage settled, searches the literature, screens studies into source
cards (code checks each quote against the text it came from), names the gaps those cards ground,
and proposes questions and hypotheses. It proposes only: code sets every ceiling and every
hypothesis's look, and a person chooses the main question through a decision.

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
from logos_data.objects import Stored
from logos_data.reads import quoted
from logos_question import (
    cards,
    data_view,
    ethics,
    evidence_comparison,
    framing,
    hypothesis_candidates,
    phases,
    proposals,
    review,
    synthesis,
)
from logos_question.data_view import ATTRIBUTE, ROW_ORDER
from logos_question.handoff import REQUEST_BACK
from logos_question.literature import fulltext, screening, trace
from logos_question.literature import work as review_work
from logos_question.literature.models import LiteraturePort, make_paper_id, utc_now_iso
from logos_question.literature.search import build_literature
from logos_question.objects import (
    Decision,
    FoundPaper,
    FullText,
    Gap,
    GapJustification,
    ProposedSources,
    ScreeningRound,
    SearchRun,
    Stance,
    Stopped,
)
from pydantic import BaseModel

from management.core.config import get_settings
from management.workspace import answer_check, intake, objects, runs
from management.workspace import ask as ask_flow
from management.workspace import context as context_engine
from management.workspace.ask import Answered, Asked, AskPlan
from management.workspace.models import Workspace
from management.workspace.phases import PhaseAccess
from management.workspace.question import store
from management.workspace.record import Actor, RecordMoved, study_reads, study_writes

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
        phases.SESOI,
        ethics.ETHICS_REVIEW,
        ATTRIBUTE,
        ROW_ORDER,
    }
)


#: Where the question agent looks before it asks what it could find itself.
#: The stops whose decision is about one named item (a checklist item, a column, a hypothesis),
#: never the study as a whole.
NAMED = frozenset({phases.ETHICS, ATTRIBUTE, phases.SESOI})
#: What the agent does with the researcher's own words at a stop.
RECORD_ANSWER = (
    "the researcher answered in their own words: record it with question_record_answer, known "
    "false when they say they do not know (your recommended option then applies as your decision)"
)
SOURCES = (
    "the selected Project Documents and academic literature; a literature-only Run starts here",
    "when a data handoff is pinned, it is the first evidence of a data question: read_input "
    "gives its overview, then read every page of topic=analyses (what the data stage computed: "
    "tests, mined subgroups, with their statistics), findings, patterns and candidates before "
    "you propose candidates, and dictionary for column meaning and timing. A lead the data "
    "stage computed but did not write up as a pattern is still a lead. When a meaning or time "
    "window for a named variable is missing, record that precise data need with "
    "question_record_data_need.",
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
        settings = get_settings()
        keys = {
            "openalex": settings.logos_openalex_api_key,
            "semantic_scholar": settings.logos_semantic_scholar_api_key,
        }
        port = app_state.question_literature = build_literature(
            SearchSettings(),
            api_keys={name: key.get_secret_value() for name, key in keys.items() if key},
        )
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
    from management.workspace.turns import read_input_tool

    read = read_input_tool(context).fn
    for item in items:
        ref = str(item.get("ref") or "") if isinstance(item, dict) else ""
        quote = answer_check.plain(item.get("quote") or "") if isinstance(item, dict) else ""
        if not ref or not quote:
            raise Refused(f"evidence is a ref with a quote copied word for word: {item}")
        if ref.startswith(context_engine.DOC):
            text = await context_engine.document_text(context.app_state, context.workspace_id, ref)
        elif ref.startswith(context_engine.RECORD):
            raise Refused("cite a project document or the pinned data publication")
        else:
            result = await read(
                ref, topic=item.get("topic"), query=item.get("query"), cursor=item.get("cursor", 0)
            )
            if not result.refs or result.refs[0].get("kind") != "data.handoff":
                raise Refused("cite a project document or the pinned data publication")
            text = "\n".join(_strings(result.data))
        if quote not in answer_check.plain(text):
            raise Refused(f"the quote is not in {ref} word for word")


def _answer_tools(context, actor: Actor) -> list[ToolSpec]:
    from management.workspace.turns import read_input_tool  # it reads the kinds, this one too

    return [*context_engine.context_toolkit(context), read_input_tool(context)]


#: What the critic of a question Workspace reads to check an answer of fact.
ANSWER_CHECK = answer_check.Checker(
    against="the selected documents in context_index (context_read or context_search) and any "
    "data handoff explicitly listed in that index (read_input with the most relevant topic). "
    "If the index lists no data "
    "handoff, check the answer against the selected documents alone",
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
            data_ws = await store.draft_data_source(db, workspace)
        readiness = await store.readiness_of(app_state, data_ws, actor)
        mapped = await context_engine.view(app_state, workspace.id)
        async with (study_writes if write else study_reads)(app_state, workspace.id) as db:
            record = await store.load(db, workspace)
            data = data_view.read(record, readiness, record.facts)
            if record.question_intake is not None:
                mapped["question_intake"] = record.question_intake
                mapped["pin_status"] = record.pin_status
                mapped["pin_reason"] = record.pin_reason
            result = work(record, phases.rows(record, data, mapped))
            if write:
                await store.flush(db, workspace, record, actor)
            return result

    async def note() -> str | None:
        return await answer_check.open_text(app_state, workspace.id)

    return PhaseAccess(run, note=note)


class LeadNote(BaseModel):
    """Why a lead of the data handoff is not pursued (``question_note_leads``)."""

    lead: str
    why: str


def question_toolkit(context) -> list[ToolSpec]:
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")
    by = f"agent:{context.role}"

    async def run(work) -> tuple[Any, list[dict[str, Any]]]:
        """Run ``work(record, data)`` on the record, with the data stage's readiness; a refusal of
        the core goes back to the agent."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            data_ws = await store.draft_data_source(db, workspace)
        readiness = await store.readiness_of(context.app_state, data_ws, actor)
        async with study_writes(context.app_state, context.workspace_id) as db:
            record = await store.load(db, workspace, capture_data_handoff=True)
            try:
                result = work(record, data_view.read(record, readiness, record.facts))
            except ValueError as error:
                raise Refused(str(error)) from error
            try:
                refs = await store.flush(db, workspace, record, actor)
            except RecordMoved as error:
                raise Refused(str(error)) from error
            if not refs:
                items = result if isinstance(result, list) else [result]
                refs = [
                    record.ref(item, workspace.id) for item in items if isinstance(item, Stored)
                ]
            return result, refs

    async def card_state(db, workspace):
        current = await runs.open_run(db, workspace.id)
        if current is None:
            raise Refused("Open a Research Run to make this decision.")
        record = await store.load(db, workspace, capture_data_handoff=True)
        if record.question_intake:
            await intake.check_documents(db, workspace.project_id, record.question_intake)
        return record, store.handoff_basis(record, current.id)

    async def preview_card(build) -> Result:
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            record, basis = await card_state(db, workspace)
            try:
                data = {"basis": basis, **build(record)}
            except ValueError as error:  # the decision cannot be made: no card is asked
                raise Refused(str(error)) from error
        return Result(data, words=_strings(data))

    async def apply_card(tool_name: str, work) -> Result:
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            key, preview = await store.approved_card(db, workspace, context.user_id, tool_name)
            record, basis = await card_state(db, workspace)
            for item in record.items(Decision):
                if item.approval_key == key:
                    return Result(
                        {"id": item.subject, "decision_id": item.id},
                        refs=[record.ref(item, workspace.id)],
                    )
            if preview.get("basis") != basis:
                raise Refused("The research changed after this card. Request a new decision.")
            try:
                subject = work(record, data_view.read(record, None, record.facts), key)
                refs = await store.flush(
                    db, workspace, record, Actor("user", context.user_id, None)
                )
            except (ValueError, RecordMoved) as error:
                raise Refused(str(error)) from error
        return Result({"id": subject.id}, refs=refs)

    async def choose_preview(
        question_id: str,
        reason: str,
        selection_level: proposals.SelectionLevel,
    ) -> Result:
        def build(record):
            options = proposals.questions(record)
            selected = proposals.find(record, question_id)
            current = (
                proposals.working_question(record)
                if selection_level == "working"
                else next(
                    (q for q in options if q.main and q.chosen_by),
                    None,
                )
            )
            purpose = framing.purpose(record)
            return {
                "current": current.model_dump() if current else None,
                "proposed": selected.model_dump(),
                "alternatives": [{"id": q.id, "text": q.text} for q in options if q != selected],
                "purpose": purpose.model_dump() if purpose else None,
                "selection_level": selection_level,
                "reason": reason,
            }

        return await preview_card(build)

    async def refused_choice(arguments) -> str | None:
        """A question that is not a current version is refused at once, naming the current one:
        no card is asked for a choice that cannot hold."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            record, _ = await card_state(db, workspace)
        try:
            proposals.find(record, str(arguments.get("question_id", "")))
        except ValueError as error:
            return str(error)
        return None

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        preview=choose_preview,
        refuses=refused_choice,
        title="Choose the {selection_level} research question",
    )
    async def question_request_choose(
        question_id: str,
        reason: str,
        selection_level: proposals.SelectionLevel,
    ) -> Result:
        """Ask the researcher to select a working question for literature, or the primary
        question after synthesis. Explain why this question serves the stated purpose and what
        it leaves open. The researcher can decline and suggest a different question."""
        if why := await refused_choice({"question_id": question_id}):
            raise Refused(why)
        return await apply_card("question_request_choose", lambda r, d, key: proposals.choose(
            r, d, question_id, by=str(context.user_id), reason=reason, level=selection_level,
            approval_key=key,
        ))  # fmt: skip

    async def refocus_preview(
        purpose_id: str, use: str, if_a: str, if_b: str, reason: str
    ) -> Result:
        def build(record):
            purpose = framing.purpose(record)
            if purpose is None or purpose.id != purpose_id:
                raise ValueError("Read the current research purpose before proposing changes.")
            return {
                "current": purpose.model_dump(),
                "proposed": {"use": use, "if_a": if_a, "if_b": if_b},
                "reason": reason,
            }

        return await preview_card(build)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        preview=refocus_preview,
        title="Change the purpose of the study",
    )
    async def question_request_refocus(
        purpose_id: str,
        use: str,
        if_a: str,
        if_b: str,
        reason: str,
    ) -> Result:
        """Ask the researcher to approve a narrower purpose. Explain which part the available
        evidence covers, what part stays open, and the consequences of the change."""

        def work(record, _data, key):
            old = framing.purpose(record)
            if old is None or old.id != purpose_id:
                raise ValueError("The purpose changed. Read it again before proposing a refocus.")
            person = str(context.user_id)
            made = framing.write_purpose(
                record, use=use, if_a=if_a, if_b=if_b, users=old.users, by=person
            )
            record.append(
                Decision(
                    stop="refocus",
                    subject=made.id,
                    choice=use,
                    reason=reason,
                    by=person,
                    approval_key=key,
                    based_on=[old.id],
                )
            )
            return made

        return await apply_card("question_request_refocus", work)

    def deferral_of(record, question_id: str, candidate_id: str, reason: str):
        """The question whose hypothesis is deferred, once the evidence is read and the
        strongest candidate was tried: deferring is the exit when growing it failed, not a way
        around the Hypothesis phase."""
        selected = proposals.find_for_deferral(record, question_id)
        order = [phase.key for phase in phases.PLAN.phases]
        if order.index(phases.PLAN.current(record)) < order.index("hypothesis"):
            raise ValueError(
                "A hypothesis is deferred only in the Hypothesis phase, once Literature and "
                "Synthesis are done: first try growing a candidate with "
                "question_propose_hypothesis (candidate_id)."
            )
        tried = {c["id"] for c in hypothesis_candidates.view(record, selected.id)}
        if candidate_id not in tried:
            raise ValueError(
                "Name the exploratory candidate you tried to grow into a hypothesis "
                "(candidate_id), and say in the reason what stopped it."
            )
        if not reason.strip():
            raise ValueError("Say what evidence or data is missing and who can provide it.")
        return selected

    async def refused_deferral(arguments) -> str | None:
        """Why the deferral would be refused (too early, no candidate tried): refused at once,
        with no card asked for a decision that cannot hold."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            record, _ = await card_state(db, workspace)
        try:
            deferral_of(record, str(arguments.get("question_id", "")),
                        str(arguments.get("candidate_id") or ""),
                        str(arguments.get("reason", "")))  # fmt: skip
        except ValueError as error:
            return str(error)
        return None

    async def defer_preview(question_id: str, reason: str, candidate_id: str = "") -> Result:
        return await preview_card(
            lambda r: {
                "question": deferral_of(r, question_id, candidate_id, reason).model_dump(),
                "candidate": candidate_id,
                "reason": reason,
                "outcome": "Research brief with the primary question and no hypothesis",
            }
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        preview=defer_preview,
        refuses=refused_deferral,
        title="Carry the question forward without a hypothesis",
    )
    async def question_defer_hypothesis(
        question_id: str, reason: str, candidate_id: str = ""
    ) -> Result:
        """Ask the learner to keep the chosen RQ and finish with a research brief when even the
        strongest candidate cannot be grown into a hypothesis. Only in the Hypothesis phase, and
        only after trying question_propose_hypothesis with that ``candidate_id``. ``reason``:
        the exact evidence or data missing, who can provide it (the data Workspace, the
        researcher, a source) and the step that would let the hypothesis continue."""

        arguments = {"question_id": question_id, "candidate_id": candidate_id, "reason": reason}
        if why := await refused_deferral(arguments):
            raise Refused(why)

        def work(record, _data, key):
            selected = deferral_of(record, question_id, candidate_id, reason)
            record.append(
                Decision(
                    stop=framing.HYPOTHESIS_DEFERRED,
                    subject=selected.id,
                    choice="deferred",
                    by=str(context.user_id),
                    reason=reason,
                    approval_key=key,
                    based_on=[candidate_id],
                )
            )
            return selected

        return await apply_card("question_defer_hypothesis", work)

    def reopen_details(record, question_id: str, reason: str):
        selected = proposals.find_for_deferral(record, question_id)
        deferral = framing.hypothesis_deferral(record, selected.id)
        if deferral is None:
            raise ValueError("The primary question has no active hypothesis deferral.")
        if not reason.strip():
            raise ValueError("Say what changed and which hypothesis work can continue.")
        return selected, deferral

    async def reopen_preview(question_id: str, reason: str) -> Result:
        def build(record):
            selected, deferral = reopen_details(record, question_id, reason)
            return {"question": selected.model_dump(), "previous_reason": deferral.reason,
                    "reason": reason}  # fmt: skip

        return await preview_card(build)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        preview=reopen_preview,
        title="Resume developing a hypothesis",
    )
    async def question_reopen_hypothesis(question_id: str, reason: str) -> Result:
        """Ask the researcher to reopen the deferred hypothesis on the current primary question
        when a source, measurement definition, or plan for checking it becomes available."""

        def work(record, _data, key):
            selected, deferral = reopen_details(record, question_id, reason)
            record.append(
                Decision(
                    stop=framing.HYPOTHESIS_DEFERRED,
                    subject=selected.id,
                    choice=framing.HYPOTHESIS_REOPENED_CHOICE,
                    by=str(context.user_id),
                    reason=reason,
                    approval_key=key,
                    based_on=[deferral.id],
                )
            )
            return selected

        return await apply_card("question_reopen_hypothesis", work)

    @tool(
        reads_outcome=True,
        changes_data=False,
        decision=False,
        title="Analyse the pinned data: {method} on {columns}",
    )
    async def question_analyse_data(
        method: Literal["subgroups", "clusters", "components", "rules"], columns: list[str]
    ) -> Result:
        """Compute on the exploration rows of the data version this study pinned, with the data
        stage's own methods, to check or extend what its handoff says: subgroups (groups of rows
        where the outcome differs from the rest, each tested, Benjamini-Hochberg over all),
        clusters, components or rules (the outcome never read). The rows held out for
        confirmation are never read. Every look at the outcome is recorded in this study's look
        ledger, so a hypothesis on these columns is labelled as stated after looking and can be
        confirmed only on unseen rows. Nothing is written to the data Workspace. The run's id can
        ground a candidate or a hypothesis. Refused when no handoff is pinned or the data stage
        has moved past the pinned version."""
        from logos_data.objects import Look, Run

        from management.workspace import kinds
        from management.workspace.record import parse

        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            held = await store.load(db, workspace)
        source, version = held.data_workspace, (held.facts or {}).get("version")
        if source is None or not held.pinned or version is None:
            raise Refused("No data handoff is pinned: there are no rows to analyse.")

        mine = kinds.kind_of(source.kind).mine
        if mine is None:
            raise Refused(f"A {source.kind} Workspace has no rows to analyse.")
        found, lines = await mine(context.app_state, source.id, version, method, columns, actor)
        kept = [item for item in map(parse, lines) if isinstance(item, Run | Look)]
        run_ids = [item.id for item in kept if isinstance(item, Run)]
        _, refs = await run(lambda record, _data: [record.append(item) for item in kept])
        out = {"run": run_ids[-1] if run_ids else None, **found}
        return Result(out, refs=refs, words=_strings(out))

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Note the leads not pursued",
    )
    async def question_note_leads(notes: list[LeadNote]) -> Result:
        """Say, for each lead of the data handoff you do not build a candidate on, why it is not
        pursued: the same pattern as another lead, too small to matter, an artefact of how the
        data was collected, outside the purpose. ``lead``: its id as question_read_data or the
        phase text lists it (a pattern or finding id, or ``<run>#<condition>`` for a subgroup or
        rule a mining run kept, or ``column:<name>`` for a column the handoff ties to the outcome
        that no search took in, when you do not search it yourself). A lead a candidate rests on
        needs no note."""

        def work(record, _data):
            known = data_view.leads(record) | {
                f"column:{c}": "unsearched column" for c in data_view.unsearched(record)
            }
            if bad := sorted({n.lead for n in notes} - known.keys()):
                raise ValueError(f"not a lead of the data handoff: {bad}")
            if empty := [n.lead for n in notes if not n.why.strip()]:
                raise ValueError(f"say why each lead is not pursued: {empty}")
            return [
                record.append(
                    Decision(
                        stop=data_view.LEAD,
                        subject=n.lead,
                        choice="not_pursued",
                        reason=n.why.strip(),
                        by=by,
                    )
                )  # fmt: skip
                for n in notes
            ]

        made, refs = await run(work)
        return Result({"noted": len(made)}, refs=refs)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Read the settled data")
    async def question_read_data() -> Result:
        """What the data stage settled: the data version, its columns and their confirmed roles,
        whether a person confirmed the domain, the looks at the outcome so far, and the questions
        the data stage left (``candidates``), how many patterns, findings and analyses its
        handoff holds (read them with read_input by topic), what its checks found (``issues``:
        carry them as limitations, never build a question on a column they make unusable) and
        the checks it skipped for want of an outcome. Consult this when the Run has a data
        input. In a literature-only Run, frame a question from the selected documents and
        literature without dataset columns. Ask for a missing domain only when it matters to the
        question."""

        def work(record, data):
            return {
                "mode": (record.question_intake or {}).get("mode"),
                "pin_status": record.pin_status,
                "pin_reason": record.pin_reason,
                "version": data.version,
                "readiness": data.readiness,
                "constraints": list(data.constraints),
                "publication": (record.facts or {}).get("publication"),
                "dictionary": (record.facts or {}).get("dictionary", []),
                "limitations": (record.facts or {}).get("limitations", []),
                "columns": sorted(data.columns),
                "roles": data.roles,
                "confirmed": data.confirmed,
                "domain": data.domain,
                "domain_known": data.domain_known,
                "looks": len(data.looks),
                "candidates": [
                    {"text": c.text, "source": c.source, "columns": list(c.columns)}
                    for c in data.candidates
                ],
                "handoff_holds": {
                    k: len((record.facts or {}).get(k) or [])
                    for k in ("analyses", "findings", "patterns")
                },
                "leads": data_view.leads(record),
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

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Record information needed from Data Workspace",
    )
    async def question_record_data_need(topic: str, query: str, reason: str) -> Result:
        """Record what the pinned Data publication could not answer and why it matters.

        The need goes into requests_back in the HWS package. DSW can later run the work under
        its own data rules and publish an updated result for review.
        """
        if not query.strip() or not reason.strip():
            raise Refused("Name the information needed and the decision it would inform.")

        def work(record, _data):
            if record.data_handoff is None:
                raise Refused("No verified Data publication is bound to this Run.")
            answer = store.read_facts(record, topic, query, 0)
            if answer["status"] != "missing":
                raise Refused("The pinned publication has entries for this topic. Read them first.")
            return record.append(
                Decision(
                    stop=REQUEST_BACK,
                    subject=answer["ref"],
                    choice=query.strip(),
                    reason=reason.strip(),
                    by=by,
                )
            )

        made, refs = await run(work)
        return Result({"recorded": made.choice, "ref": made.subject}, refs=refs)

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
            refs=refs,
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
        return Result({"stopped": made.id}, refs=refs)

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
            refs=refs,
        )

    async def look(work) -> Any:
        """Read ``work(record)`` on the Workspace's record, writing nothing."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            return work(await store.load(db, workspace))

    code = nonce_for(None, str(context.workspace_id))

    async def public_policy() -> str:
        policy = await look(lambda r: (r.question_intake or {}).get("public_sources"))
        if policy == "selected_only":
            raise Refused("This Run uses only the sources selected in its intake.")
        return policy or "search_allowed"

    async def logged(
        report,
        queries: list[str],
        policy: str,
        *,
        purpose: str,
        target: str = "",
        filters: dict | None = None,
    ) -> dict[str, Any]:
        """Put a search's papers on the record with its log, and say what it found."""
        records = [cards.found_paper(p) for p in report.papers]
        hits = sum(stats.papers for stats in report.per_source.values())
        plan = await look(review.protocol)
        provenance = trace.explain(report, purpose=purpose, target=target, filters=filters or {})
        provenance["protocol_id"] = plan.id if plan else None
        if policy == "propose_first" and records:
            proposal = ProposedSources(
                queries=queries,
                found=max(hits, len(records)),
                records=records,
                errors=report.errors,
                sources=sorted(report.per_source),
                trace=provenance,
            )
            await run(lambda record, _: record.append(proposal))
            return {
                "status": "awaiting_approval",
                "proposal": proposal.id,
                "papers": [_compact(p, code) for p in records[:SHOWN]],
                "errors": report.errors,
            }

        def work(record, _data):
            seen = set(review.found(record))
            made = review.log_search(
                record, queries=queries, found=max(hits, len(records)), records=records,
                errors=report.errors, by=by, sources=sorted(report.per_source),
                trace=provenance,
            )  # fmt: skip
            return made, [r for r in made.records if r.id not in seen]

        (made, new), _ = await run(work)
        return {
            "search_id": made.id,
            "retrieved": made.found,
            "purpose": purpose,
            "found": len(records),
            "new": len(new),
            "papers": [_compact(p, code) for p in new[:SHOWN]],
            "more": max(len(new) - SHOWN, 0),
            "errors": report.errors,
        }

    async def preview_sources(proposal_id: str, paper_ids: list[str]) -> Result:
        proposal = await look(
            lambda r: next((p for p in r.items(ProposedSources) if p.id == proposal_id), None)
        )
        papers = (
            [_compact(p, code) for p in proposal.records if p.id in paper_ids] if proposal else []
        )
        return Result({"papers": papers}, words=_strings(papers))

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        preview=preview_sources,
        title="Add public sources to the review",
    )
    async def question_approve_sources(proposal_id: str, paper_ids: list[str]) -> Result:
        """Ask the researcher to add these papers from a source proposal to the Run's corpus."""

        def work(record, _data):
            if (record.question_intake or {}).get("public_sources") != "propose_first":
                raise Refused("This Run does not accept proposed sources.")
            proposal = next((p for p in record.items(ProposedSources) if p.id == proposal_id), None)
            if proposal is None:
                raise Refused("This source proposal is outside the current Run.")
            wanted = set(paper_ids)
            selected = [p for p in proposal.records if p.id in wanted]
            if not selected or {p.id for p in selected} != wanted:
                raise Refused("Choose the paper IDs offered by this proposal.")
            existing = next(
                (
                    r
                    for r in record.items(SearchRun)
                    if proposal.id in r.based_on and set(r.papers) == wanted
                ),
                None,
            )
            return existing or review.log_search(
                record,
                queries=proposal.queries,
                found=proposal.found,
                records=selected,
                errors=proposal.errors,
                by=str(context.user_id),
                sources=proposal.sources,
                proposal=proposal.id,
                trace=proposal.trace,
            )

        made, refs = await run(work)
        return Result({"accepted": made.papers}, refs=refs)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Search the literature",
    )
    async def question_search_literature(
        queries: list[str],
        limit: int = 10,
        purpose: Literal["map", "counterevidence"] = "map",
        target: str = "",
        year_min: int = 0,
    ) -> Result:
        """Search the open literature for ``queries`` (one idea each, in English). Every paper
        found goes on the record with the search's log, so each keeps a status (not screened until
        you screen it) and code counts the review's flow. ``limit``: papers per query from each
        source, as many as the question needs; a source answers up to its own maximum. Returns the
        papers new to this review (id, title, year, doi, open: an open copy whose full text
        question_read_fulltext reads), the first ones listed; read them with
        their abstracts, page by page, with question_read_papers. Titles come framed as text from
        outside. Use purpose=counterevidence to find null, mixed or opposing results and set
        target to the claim or question you want to challenge."""
        if not queries:
            raise Refused("name at least one query")
        if purpose == "counterevidence" and not target.strip():
            raise Refused("Name the claim to test against contrary evidence.")
        policy = await public_policy()
        filters = {"limit": max(1, limit), "year_min": max(0, year_min)}
        report = await literature_of(context.app_state).search(list(queries), **filters)
        out = await logged(
            report, list(queries), policy, purpose=purpose, target=target, filters=filters
        )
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
        policy = await public_policy()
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
        out = await logged(
            report,
            [f"{d}:{i}" for i, _ in seeds for d in directions],
            policy,
            purpose="citations",
            filters={"limit": max(1, limit)},
        )
        return Result(out)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Read the papers found",
    )
    async def question_read_papers(
        status: Literal["not_screened", "included", "excluded", "all"] | None = None,
        offset: int = 0,
        limit: int = 20,
        ids: list[str] | None = None,
        screening_round: ScreeningRound | None = None,
    ) -> Result:
        """Read the papers the review found, with their abstracts, to screen them: by ``status``
        (not_screened first), a page at a time (``offset``, ``limit``), or the papers ``ids``.
        With ``screening_round``, list reports eligible for the round and still needing a decision.
        After saving decisions, request the first page again because resolved reports drop out."""

        def work(record):
            plan = review.protocol(record)
            rounds = screening.decisions(record, plan.id) if plan else {}
            return review.found(record), review.statuses(record), rounds

        found, status_of, rounds = await look(work)
        status = status or ("all" if screening_round else "not_screened")
        page_start = max(0, offset)
        page_size = max(1, min(limit, 50))
        if ids:
            unknown = [i for i in ids if i not in found]
            if unknown:
                raise Refused(f"no paper {unknown} in this Workspace's searches")
            chosen = [found[i] for i in ids]
        else:
            eligible = [
                p
                for i, p in found.items()
                if status in ("all", status_of[i])
                and (
                    screening_round is None
                    or (
                        screening.earlier_rounds_allow(rounds, i, screening_round)
                        and (
                            (i, screening_round) not in rounds
                            or (
                                screening_round == "full_text"
                                and rounds[(i, screening_round)].outcome == "pending"
                            )
                        )
                    )
                )
            ]
            eligible.sort(key=lambda paper: "project_documents" not in paper.providers)
            chosen = eligible[page_start : page_start + page_size]
        counts = dict(sorted(Counter(status_of.values()).items()))
        papers = [
            _compact(p, code, status_of[p.id])
            if screening_round == "title"
            else _read(p, code, status_of[p.id])
            for p in chosen
        ]
        result = {"papers": papers, "counts": counts, "total": len(found)}
        if not ids:
            result["eligible"] = len(eligible)
            result["next"] = (
                page_start + page_size if page_start + page_size < len(eligible) else None
            )
        refs = [
            objects.ref(
                "literature.abstract" if screening_round != "title" and p.abstract
                else "literature.title", p.id, None)
            for p in chosen
        ]  # fmt: skip
        return Result(result, refs=refs)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Read the review work")
    async def question_review_work(limit: int = 10, offset: int = 0) -> Result:
        """Resume the review. See selected documents first, each report's next research action,
        current screening and checked evidence. Extract eligible reports that have useful
        passages. Search for complementary and contrary sources when the Run allows it."""

        def work(record):
            result = review_work.progress(record, limit=limit, offset=offset)
            for item in result["items"]:
                item["title"] = frame(item["title"], code)
            question = proposals.working_question(record)
            intake = record.question_intake or {}
            return {
                **result,
                "working_question": question.text if question else None,
                "public_sources": intake.get("public_sources", "search_allowed"),
                "selected_documents": [
                    {"id": f"doc:{doc['sha256'][:12]}", "name": doc["name"]}
                    for doc in intake.get("documents", [])
                ],
            }

        return Result(await look(work))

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
        policy = await public_policy()
        report = await literature_of(context.app_state).lookup(wanted)
        out = await logged(report, [f"doi:{d}" for d in wanted], policy, purpose="lookup")
        return Result(out)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Add a selected paper")
    async def question_register_document(
        document_id: str, title: str, abstract: str = "", doi: str = "", reported_type: str = ""
    ) -> Result:
        """Add a scholarly paper from a selected Project Document to the screening corpus.

        Use an ID from context_index. Copy the title and any available abstract, DOI and
        publication type word for word from that document. Leave missing metadata empty.
        The selected text is pinned for full-text screening and exact finding extraction.
        """
        scoped_run = await look(lambda r: r.run_id)
        if scoped_run is None:
            raise Refused("Select the document in this Run's research intake first.")
        content = await context_engine.document_text(
            context.app_state, context.workspace_id, document_id
        )
        if not title or not all(
            quoted(field, content) for field in (title, abstract, doi, reported_type) if field
        ):
            raise Refused("Copy the paper's metadata from the selected document.")
        paper = FoundPaper(
            id=make_paper_id(doi, "", title, metadata=document_id),
            title=title,
            abstract=abstract,
            doi=doi,
            pub_type=reported_type,
            providers=["project_documents"],
            source_records=[{"provider": "project_documents", "source_id": document_id}],
        )

        def work(record, _data):
            if record.run_id != scoped_run:
                raise Refused("The selected source belongs to an earlier Run.")
            protocol = review.protocol(record)
            made = review.log_search(
                record, queries=[document_id], found=1, records=[paper], errors=[],
                sources=["project_documents"], by=by, trace={
                    "purpose": "selected_document",
                    "searched_at": utc_now_iso(),
                    "protocol_id": protocol.id if protocol else None,
                    "retrieved": [{"provider": "project_documents", "source_id": document_id,
                                   "report_id": paper.id, "type_reported": reported_type}],
                },
            )  # fmt: skip
            paper_id = made.papers[0]
            reading = review.full_texts(record).get(paper_id)
            text = fulltext.plain_sections(content, fulltext.MAX_CHARS)
            text = text or content[: fulltext.MAX_CHARS]
            if text and (
                reading is None
                or not any(
                    row.get("provider") == "project_documents"
                    and row.get("source_id") == reading.url
                    for row in review.found(record)[paper_id].source_records
                )
            ):
                reading = record.append(
                    FullText(
                        paper=paper_id,
                        url=document_id,
                        text=text,
                        by=by,
                        based_on=[made.id],
                    )
                )
            return {"paper_id": paper_id, "source": document_id, "full_text_ready": bool(reading)}

        made, refs = await run(work)
        return Result(made, refs=refs)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Read the full text of a paper",
    )
    async def question_read_fulltext(paper_id: str, start: int = 0) -> Result:
        """Read a selected document or an open-access paper's full text, to judge what
        the study did and found beyond its abstract and to quote it. The text is fetched once
        from the address its source gave, only from open-access hosts, and kept on the record, so
        a quote of it is checked by code; read on from ``next``. Record the resulting full-text
        screening with question_screen_round. An unavailable copy gives a reason to record in
        that round. In a rapid review, an abstract can still be used with its limitation."""
        found, read, protocol, scoped_run = await look(
            lambda r: (review.found(r), review.full_texts(r), review.protocol(r), r.run_id)
        )
        paper = found.get(paper_id)
        if paper is None:
            raise Refused(f"no paper {paper_id} in this Workspace's searches")
        kept = read.get(paper_id)
        if kept is None:
            local = next(
                (source["source_id"] for source in paper.source_records
                 if source.get("provider") == "project_documents"),
                None,
            )  # fmt: skip
            url = local or paper.oa_url
            if local:
                original = await context_engine.document_text(
                    context.app_state, context.workspace_id, local
                )
                text = fulltext.plain_sections(original, fulltext.MAX_CHARS)
                text = text or original[: fulltext.MAX_CHARS]
            else:
                fetch = getattr(context.app_state, "question_fulltext", None) or _fetch_fulltext
                text = await fetch(url) if url else None
            if not text:
                reason = (
                    "the source could not be read" if url else "no open-access copy was indexed"
                )
                if protocol and protocol.staged:
                    return Result(
                        {
                            "status": "unavailable",
                            "paper_id": paper_id,
                            "reason": reason,
                            "next_action": "Record full_text as unavailable with the same reason.",
                        },
                        refs=[objects.ref("literature.full_text_unavailable", paper_id, None)],
                    )
                raise Refused(reason)
            made = FullText(paper=paper_id, url=url, text=text, by=by)

            def save(record, _data):
                if record.run_id != scoped_run:
                    raise Refused("The reading belongs to an earlier Run.")
                return review.full_texts(record).get(paper_id) or record.append(made)

            kept, _ = await run(save)
        begin = max(0, min(start, len(kept.text)))
        part = kept.text[begin : begin + READ_CHARS]
        rest = begin + len(part)
        refs = [objects.ref("literature.full_text_excerpt", paper_id, kept.version)] if part else []
        return Result(
            {"text": frame(part, code), "url": kept.url, "total": len(kept.text),
             "next": rest if rest < len(kept.text) else None},
            refs=refs,
        )  # fmt: skip

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Screen papers at {round_name}",
    )
    async def question_screen_round(
        round_name: ScreeningRound,
        studies: list[screening.ScreeningInput],
    ) -> Result:
        """Save a batch of title, abstract or full-text decisions under the current protocol.

        Use criterion IDs like include_1 or exclude_2. A broad title may stay pending and move
        to abstract. A missing abstract or inaccessible full text is unavailable with a reason.
        Review eligible sources into cards after the screening rounds.
        """
        result, refs = await run(
            lambda record, _data: screening.batch(
                record, round_name=round_name, items=studies, by=by
            )
        )
        return Result(result, refs=refs)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Screen studies")
    async def question_screen(studies: list[Screening]) -> Result:
        """Screen papers the review found into source cards, one or many at once: each kept or set
        aside by a line of the protocol (``criterion`` can be its ID or its text),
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
        found, read, scope = await look(
            lambda r: (review.found(r), review.full_texts(r), r.question_intake or {})
        )
        registered = None
        if scope.get("public_sources", "search_allowed") == "search_allowed":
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
            full = read.get(paper.id)
            text = None if full is None else f"{paper.abstract}\n\n{full.text}"
            depth = (
                "full_text" if full is not None and quoted(study.quote, full.text) else "abstract"
            )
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
                criterion=study.criterion, stance=study.stance, text=text, evidence_depth=depth,
            )))  # fmt: skip

        def work(record, _data):
            out = []
            protocol = review.protocol(record)
            criteria = screening.criteria(protocol) if protocol else {}
            for study, card in made:
                if card.criterion in criteria:
                    card = card.model_copy(update={"criterion": criteria[card.criterion]})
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
            refs=refs,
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
        review_kind: Literal["scoping", "rapid", "systematic", "exploratory", ""] = "",
        review_reason: str = "",
        stopping_rule: str = "",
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
                kind_why=review_reason, stopping_rule=stopping_rule,
                staged=r.question_intake is not None or bool(stopping_rule),
            )
        )  # fmt: skip
        return Result(
            {"protocol": made.id, "version": made.version, "criteria": screening.criteria(made)},
            refs=refs,
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Record the review scope")
    async def question_record_review_scope(reason: str) -> Result:
        """Record what the review covered and why the evidence does not justify a research gap.

        Be explicit about missing sources, unavailable full text or a descriptive research aim.
        The note is tied to the current searches and protocol and carried into the handoff.
        """
        made, refs = await run(
            lambda record, _data: review.scope_note(record, reason=reason, by=by)
        )
        return Result({"scope": made.id, "reason": made.reason}, refs=refs)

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
            refs=refs,
        )

    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Group reports of one study"
    )
    async def question_link_study_reports(reports: list[str], reason: str) -> Result:
        """Link separate reports after checking that they describe the same study or sample."""
        group, refs = await run(
            lambda r, _d: synthesis.group_reports(
                r,
                reports=reports,
                reason=reason,
                by=by,
            )
        )
        return Result({"study": group.id, "reports": group.reports}, refs=refs)

    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Compare research findings"
    )
    async def question_compare_evidence(comparison: evidence_comparison.ComparisonInput) -> Result:
        """Compare checked findings from independent studies.

        State the common question or measure, what differs in their designs or results, the
        limits of the comparison, and the next useful check. Keep the studies' claims and
        estimates distinct when the designs answer different questions.
        """
        made, refs = await run(lambda record, _data: evidence_comparison.record_comparison(
            record, comparison, by=by,
        ))  # fmt: skip
        return Result({"comparison": made.id, "findings": made.findings}, refs=refs)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Record a matrix finding")
    async def question_record_finding(
        claim: str,
        card: str,
        population: str,
        study_design: str,
        measure: str,
        direction: Literal["supports", "against", "mixed", "null", "not_tested", "unclear"],
        locator: str,
        effect: str = "",
        uncertainty: str = "",
        applicability: str = "",
    ) -> Result:
        """Add a finding to an existing checked source card. For newly read reports, use
        question_extract_finding to save the checked passage and finding in one operation.
        Distinguish null findings, contradictory results, and claims the study did not test.
        Copy numerical effects and uncertainty only when the source gives them and name the passage.
        """
        made, refs = await run(
            lambda r, _d: synthesis.add_finding(
                r,
                claim=claim,
                card=card,
                population=population,
                study_design=study_design,
                measure=measure,
                direction=direction,
                locator=locator,
                effect=effect,
                uncertainty=uncertainty,
                applicability=applicability,
                by=by,
            )
        )
        return Result({"finding": made.id, "direction": made.direction}, refs=refs)

    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Extract a checked finding"
    )
    async def question_extract_finding(
        paper_id: str,
        quote: str,
        depth: Literal["abstract", "full_text"],
        claim: str,
        population: str,
        study_design: str,
        measure: str,
        direction: Literal["supports", "against", "mixed", "null", "not_tested", "unclear"],
        locator: str,
        effect: str = "",
        uncertainty: str = "",
        applicability: str = "",
    ) -> Result:
        """While reading an eligible paper, save a word-for-word passage and its finding together.
        Provide the study's population, design and measure, and mark details the source leaves
        unclear. Use the same claim wording when comparing studies on the same question. Record
        null results, contrary evidence and limits alongside supporting results."""
        made, refs = await run(lambda record, _data: synthesis.extract(
            record, paper_id=paper_id, quote=quote, depth=depth, claim=claim, by=by,
            population=population, study_design=study_design, measure=measure,
            direction=direction, locator=locator, effect=effect, uncertainty=uncertainty,
            applicability=applicability,
        ))  # fmt: skip
        return Result(
            {"finding": made.id, "card": made.card, "paper_id": paper_id, "depth": depth,
             "source_version": made.source_version}, refs=refs,
        )  # fmt: skip

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Record an evidence limit")
    async def question_limit_extraction(paper_id: str, reason: str) -> Result:
        """Record why a readable eligible report yields no usable finding for the question.

        Name the missing measure, population or result. The reason is attached to the reading
        assessed and revisited if that source or its screening changes.
        """
        made, refs = await run(lambda record, _data: review_work.limit_extraction(
            record, paper_id=paper_id, reason=reason, by=by,
        ))  # fmt: skip
        return Result({"paper_id": paper_id, "limit": made.id, "reason": made.reason}, refs=refs)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Record a gap")
    async def question_add_gap(
        kind: str,
        text: str,
        sources: list[str],
        scope: str = "",
        justification: GapJustification | None = None,
        replaces: str = "",
    ) -> Result:
        """Name what the literature has not answered. ``kind``: context, conflict, method,
        measurement or new. ``sources``: the ids of the cards it rests on, each kept with a
        checked quote; a ``new`` gap cites the cards screened in the search that found nothing.
        ``scope``: the sources searched and up to when, so the gap claims only "not found within
        this scope"; a gap without it stays open in the synthesis phase."""

        def work(record, _data):
            if record.question_intake is not None and (justification is None or not scope.strip()):
                raise ValueError(
                    "Give the scope, what is known, which studies establish it, what remains "
                    "open, evidence it remains open, and what this study would contribute."
                )
            gap = Gap(
                kind=kind,
                text=text,
                scope=scope.strip(),
                proposed_by=by,
                based_on=list(sources),
                justification=justification,
                corpus=review.corpus_basis(record) if justification else [],
                replaces=replaces,
            )
            if problems := synthesis.gap_issues(record, gap):
                raise ValueError("; ".join(problems))
            return record.append(gap)

        made, refs = await run(work)
        return Result({"gap": made.id}, refs=refs)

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
            refs=refs,
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Draft hypotheses to explore",
    )
    async def question_propose_hypothesis_candidates(
        question_id: str, candidates: list[hypothesis_candidates.CandidateInput]
    ) -> Result:
        """Give the researcher plausible answers to a working question early in the study.

        Give the leading answer and its rivals, 2 to 4 in all, built from the data handoff and
        the literature together; when the evidence leaves fewer real rivals, say which rival is
        weakest and why rather than pad. Give each a mechanism, a predicted observation, what
        would distinguish it, and a feasible check. The independent challenge scores each.
        Before leading with one lead of the data handoff, weigh every lead on the same footing:
        its effect size (not only its p), on which part of the data, how many comparisons its
        search made, measurement and timing, barred columns, and what the researcher could act
        on under the purpose (who is at risk, not only who is safe); compute a missing
        comparable size on the exploration part. A column no search took in is not evidence of
        no effect. An observation that "distinguishes" rivals must come out differently under
        each, not just be larger under one.
        With a data handoff, build them first on what the data stage computed: refs may be the
        ids of its analyses, findings and patterns (read_input topics), and code labels them as
        stated after looking. Otherwise refs are checked source card IDs or evidence finding
        IDs; an empty list while selected documents have only been read for context. Refine
        candidates when checked evidence arrives.
        These drafts carry an exploratory assurance level.
        """
        made, refs = await run(lambda record, data: hypothesis_candidates.propose(
            record, data, question_id, candidates, by=by,
        ))  # fmt: skip
        return Result({
            "question": question_id, "assurance": "exploratory",
            "candidates": [{"id": item.id, "statement": item.statement, "look": item.look}
                           for item in made],
        }, refs=refs)  # fmt: skip

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Propose a hypothesis")
    async def question_propose_hypothesis(
        question_id: str,
        form: Literal["effect", "performance", "structure", "equivalence"],
        statement: str = "",
        theory: str = "",
        theory_grounds: list[str] | None = None,
        mechanism: str = "",
        candidate_id: str = "",
        prediction: str = "",
        refuted_if: str = "",
        secondary: list[str] | None = None,
        columns_json: str = "{}",
        sesoi_json: str = "",
        reasoning: list[str] | None = None,
        grounds: list[str] | None = None,
        rival: bool = False,
        rival_prediction: str = "",
        replaces: str = "",
        test_json: str = "",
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
        its prediction differs. ``grounds``: kept cards with a checked quote, or the ids of the
        data handoff's analyses, findings and patterns it rests on. Code computes whether it is
        stated before or after its columns were looked at.
        ``candidate_id``: grow the hypothesis from one of the question's exploratory candidates.
        What you leave out (statement, mechanism, columns, what would refute it) is taken from
        the candidate, and what it cannot give, a general theory or a predicted direction, is
        carried in the hypothesis's limits: develop the strongest candidate this way rather than
        defer, and sharpen it later with a new version.
        ``replaces``: to revise a hypothesis (new grounds, a sharper prediction, a source that
        left the review), the id of the current one: the new one is its next version, and the
        question still holds the same hypotheses. Without it, a new hypothesis is added.
        ``test_json``: how design tests it, in the shape the question takes, {"quantity": what
        is computed to judge it (a contrast, a model's score on held-out rows, a structure's
        stability, a rate); "unit": what one independent unit is and how rows group; "rows":
        which rows test
        it and whether their split allows it (say so plainly when it does not, and what data
        would); "supports", "refutes", "undecided": the result for each; "decision": what each
        result changes for the purpose}. A rival worth a hypothesis is one whose prediction
        differs in what could be observed, not the main hypothesis with its sign flipped."""
        columns = _json(columns_json, "columns_json")
        sesoi = _json(sesoi_json, "sesoi_json") if sesoi_json else None
        chain = {
            "theory": theory,
            "theory_grounds": list(theory_grounds or []),
            "mechanism": mechanism,
            "secondary": list(secondary or []),
        }
        test = _json(test_json, "test_json") if test_json else None
        optional = {
            k: v
            for k, v in (
                ("prediction", prediction),
                ("refuted_if", refuted_if),
                ("sesoi", sesoi),
                ("test", test),
            )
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
                candidate=candidate_id or None,
                replaces=replaces or None,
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
            refs=refs,
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Ask for an independent challenge",
    )
    async def question_request_challenge() -> Result:
        """Once the main question is chosen and its hypotheses drafted, a reviewer on another
        model challenges them before they are fixed: a stronger lead, a missing rival, a test
        that cannot run as specified, evidence used beyond what it shows; and it scores every
        candidate and hypothesis 1 to 10 on data, literature, testable, purpose and novelty. It
        takes a few minutes and changes nothing; recheck each point on the data and answer it
        (question_answer_challenge), and show the researcher the score table as the reviewer
        gave it, with why, when you offer the hypotheses to choose from. Ask again after the
        candidates or hypotheses changed, so the new versions are scored."""
        from management.core.errors import APIError
        from management.workspace.question import challenge

        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
        try:
            made = await challenge.challenge(context.app_state, workspace, context.user_id)
        except APIError as error:
            raise Refused(str(error)) from error
        return Result(
            {
                "challenge": made["id"],
                "state": made["state"],
                "reason": made.get("reason", ""),
                "points": [{"index": i, **p} for i, p in enumerate(made.get("points", []))],
                "scores": made.get("scores", []),
                "set_aside": made.get("set_aside", []),
            }
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Answer a challenge")
    async def question_answer_challenge(
        index: int,
        verdict: Literal["accepted", "rejected"],
        reason: str,
        evidence: list[str],
    ) -> Result:
        """Answer one point of the latest challenge after rechecking it on the data: ``accepted``
        once the work is changed for it (a new question version, a hypothesis revised, a rival
        added), or ``rejected`` when the recheck shows it does not hold. ``reason``: what the
        recheck found; ``evidence``: the ids read."""
        from logos_question import challenge as core

        made, refs = await run(
            lambda r, d: core.answer(r, index, verdict, reason, list(evidence), by)
        )
        return Result({"answered": made.subject, "decision": made.id}, refs=refs)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Withdraw a hypothesis")
    async def question_withdraw_hypothesis(hypothesis_id: str, reason: str) -> Result:
        """Withdraw one of your current hypotheses: a duplicate, or a draft you no longer hold
        (to change one you still hold, propose its new version with ``replaces``). ``reason``:
        why, in one sentence. It stays on the record, out of the current set."""
        made, refs = await run(
            lambda r, d: proposals.withdraw_hypothesis(r, hypothesis_id, reason, by)
        )
        return Result({"withdrawn": hypothesis_id, "decision": made.id}, refs=refs)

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
            refs=refs,
        )

    def _subject(stop: str, subject: str) -> str:
        """What a decision at ``stop`` is about: the subject named, or, for a stop on the study
        as a whole (goal, sensitive, domain, gap, theory), the stop itself."""
        subject = subject.strip()
        if not subject and stop in NAMED:
            raise Refused(f"a question at {stop} names its subject (the item or the column)")
        return subject or stop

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
            subject=_subject(asked.extra["stop"], asked.extra["subject"]),
            choice=made.text,
            reason=asked.question,
            known=True,
            by=by if made.response == "method" else str(context_of_tool.user_id),
        )
        saved, refs = await run(lambda r, _d: r.append(decision))
        made.data |= {"answer": saved.choice, "known": True, "decision": saved.id}
        made.refs = refs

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
        subject = _subject(stop, subject or str(arguments.get("subject") or ""))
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
            refs=refs,
        )

    plan = AskPlan(sources=SOURCES, after=_decided, check=ANSWER_CHECK)

    async def handoff_preview(summary: str | None = None) -> Result:
        from management.core.errors import APIError
        from management.workspace.question.routes import publish_handoff

        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            current = await runs.open_run(db, workspace.id)
            if current is None:
                raise Refused("No Run is open.")
            record = await store.load(db, workspace, capture_data_handoff=True)
            if record.question_intake:
                await intake.check_documents(db, workspace.project_id, record.question_intake)
            source = await store.draft_data_source(db, workspace)
        readiness = await store.readiness_of(context.app_state, source, actor)
        try:
            draft = publish_handoff(
                record,
                readiness,
                by=by,
                restatement=summary,
                run_id=current.id,
            )
        except APIError as error:
            raise Refused(str(error)) from error
        document = draft.document or {}
        hypotheses = document.get("hypotheses", [])
        data = {
            "basis": store.handoff_basis(record, current.id),
            "run_id": current.id,
            "document_sha256": draft.document_sha256,
            "question": document.get("question"),
            "hypotheses": hypotheses,
            "readiness": (document.get("readiness") or {}).get("level"),
            "package_kind": "hypothesis_package" if hypotheses else "research_brief",
            "stopped": document.get("stopped"),
            "limitations": document.get("limitations", []),
            "data_handoff": draft.data_handoff.model_dump() if draft.data_handoff else None,
        }
        return Result(data, words=_strings(data))

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Preview the handoff")
    async def question_preview_handoff() -> Result:
        """Preview the current package and get its basis for question_request_handoff."""
        return await handoff_preview()

    async def preview_handoff_card(summary: str, basis: str) -> Result:
        proposed = await handoff_preview(summary)
        if proposed.data["basis"] != basis:
            raise Refused("Read the updated handoff before asking for approval.")
        return proposed

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["published"],
        title="Hand the study on",
        preview=preview_handoff_card,
    )
    async def question_request_handoff(summary: str, basis: str) -> Result:
        """Ask the researcher to publish the research brief or hypothesis package in the handoff
        phase. A brief carries the research forward but cannot start an ED design input.
        ED evaluates the protocol, data permissions and confirmation level for a hypothesis.
        ``summary``: in plain words, what is handed (the main question and its hypotheses, or
        the stop and its reason) and the limits it carries. Use the basis returned by
        question_preview_handoff, so approval applies to the same package.
        On approval the platform publishes the package as the researcher does: an objection of
        the review still open goes in as a limitation, a study changed since the review says so,
        and a claim on a quote code did not find, or a column known only after the outcome used
        as its cause or predictor, refuses it with why. Once it is published the handoff is done:
        end the turn with a short summary of what was handed and its limits, from this result."""
        from management.core.errors import APIError
        from management.workspace.question.routes import publish_handoff

        if not summary.strip():
            raise Refused("say what is handed and the limits it carries")
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            data_ws = await store.draft_data_source(db, workspace)
            run = await runs.open_run(db, context.workspace_id)
        if run is None:
            raise Refused("no Run is open: the researcher starts one to hand the study on")
        readiness = await store.readiness_of(context.app_state, data_ws, actor)
        # the researcher who approved the card is the one who hands on
        person = Actor("user", context.user_id, None)
        async with study_writes(context.app_state, context.workspace_id) as db:
            _, approved = await store.approved_card(
                db,
                workspace,
                context.user_id,
                "question_request_handoff",
            )
            record = await store.load(db, workspace, capture_data_handoff=True)
            if record.question_intake:
                await intake.check_documents(db, workspace.project_id, record.question_intake)
            current = await runs.open_run(db, context.workspace_id)
            if (
                current is None
                or current.id != run.id
                or approved.get("basis") != basis
                or basis != store.handoff_basis(record, run.id)
            ):
                raise Refused(
                    "The preview changed. Read the current package and request approval again."
                )
            try:
                made = publish_handoff(record, readiness, by=str(context.user_id),
                                       restatement=summary, run_id=str(run.id))  # fmt: skip
                if made.document_sha256 != approved.get("document_sha256"):
                    raise Refused("The document has changed since the researcher approved it.")
                refs = await store.flush(db, workspace, record, person)
            except APIError as error:
                raise Refused(error.message) from error
            except RecordMoved as error:
                raise Refused(str(error)) from error
        document = made.document or {}
        return Result(
            {"published": made.id, "outcome": document.get("outcome"),
             "limitations": document.get("limitations", [])},
            refs=refs or [record.ref(made, workspace.id)], words=["published"],
        )  # fmt: skip

    def operational_question(arguments) -> str | None:
        actions = {
            "choose": "question_request_choose",
            "choose_question": "question_request_choose",
            "primary_question": "question_request_choose",
            "working_question": "question_request_choose",
            "refocus": "question_request_refocus",
            "change_purpose": "question_request_refocus",
            "handoff": "question_request_handoff",
            "stop": "question_stop",
        }
        action = actions.get(arguments.get("stop")) or actions.get(arguments.get("subject"))
        return f"Use {action} for that Workspace decision." if action else None

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        asks=ask_flow.asks_for(context.app_state, context.workspace_id, plan),
        waits=ask_flow.waits,
        refuses=operational_question,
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
        (options with their consequences, one recommended: what you would decide from the goal and
        the evidence; at sensitive and ethics, the answer that protects people). ``scope``: what the
        question is about; ``blocks``: the tools that wait if it is put off; ``detail``: the
        question explained in plain words (what is asked, why it matters, what each option
        changes), short. The researcher may answer in their own words, "I don't know" too: record
        it with ``question_record_answer``; not knowing is kept as not known, never as an answer
        you invent. An answer of fact is checked by the independent critic against the documents
        and the data stage's handoff; when your instructions say it found the answer at odds with
        them, ask again in new words about the context, showing its evidence, with
        ``follows_check`` set to that check's id. Never change their answer yourself."""
        if refusal := operational_question({"stop": stop, "subject": subject}):
            raise Refused(refusal)
        if stop not in STOPS:
            raise Refused(f"stop is one of {sorted(STOPS)}")
        subject = _subject(stop, subject)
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
        question_request_choose,
        question_request_refocus,
        question_defer_hypothesis,
        question_reopen_hypothesis,
        question_stop,
        question_preview_handoff,
        question_request_handoff,
        question_read_data,
        question_analyse_data,
        question_note_leads,
        question_record_data_need,
        question_search_literature,
        question_approve_sources,
        question_follow_citations,
        question_read_papers,
        question_review_work,
        question_lookup_papers,
        question_register_document,
        question_read_fulltext,
        question_screen,
        question_screen_round,
        question_write_protocol,
        question_record_review_scope,
        question_appraise_source,
        question_add_gap,
        question_link_study_reports,
        question_compare_evidence,
        question_record_finding,
        question_extract_finding,
        question_limit_extraction,
        question_propose,
        question_propose_hypothesis_candidates,
        question_propose_hypothesis,
        question_withdraw_hypothesis,
        question_request_challenge,
        question_answer_challenge,
    ]
