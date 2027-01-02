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
import dataclasses
import hashlib
import json
import time
from contextlib import contextmanager
from inspect import cleandoc
from typing import Any, Literal

from logos_agent import Option, Refused, Result, ToolSpec, tool
from logos_agent.framing import frame, nonce_for
from logos_agent.questions import EASY, Context, Pick, Picture
from logos_data.objects import NO_REASON, Run, Stored
from logos_data.reads import quoted
from logos_data.statements import IN_WORDS, MOMENTS, STUDY, Statement, known_of
from logos_question import (
    cards,
    data_view,
    ethics,
    evidence_comparison,
    framing,
    hypothesis_candidates,
    phases,
    proposals,
    rules,
    studies,
    synthesis,
)
from logos_question.data_view import ATTRIBUTE, ROW_ORDER, TIMING, VALUES
from logos_question.families import Family
from logos_question.handoff import REQUEST_BACK
from logos_question.literature import fulltext, screening, trace
from logos_question.literature import note as paper_note
from logos_question.literature import work as review_work
from logos_question.literature.models import make_paper_id, normalise_doi, utc_now_iso
from logos_question.objects import (
    Decision,
    Edge,
    FoundPaper,
    FullText,
    Gap,
    GapJustification,
    GapKind,
    Meaning,
    Need,
    Prediction,
    ProposedSources,
    Question,
    SearchRun,
    Sesoi,
    StudyAnswer,
    TestPlan,
    UnreadText,
)
from pydantic import BaseModel, Field, ValidationError

from management.workspace import answer_check, intake, objects, report, runs
from management.workspace import ask as ask_flow
from management.workspace import context as context_engine
from management.workspace.ask import Answered, Asked, AskPlan
from management.workspace.models import Workspace
from management.workspace.phases import PhaseAccess
from management.workspace.question import expectations, store, survey
from management.workspace.question import results as question_results
from management.workspace.question.literature import literature_of
from management.workspace.readable import short_levels
from management.workspace.record import Actor, RecordMoved, study_reads, study_writes
from management.workspace.run_scope import requested_run, studio_read
from management.workspace.statements import NAME_IT, said_in, state


@contextmanager
def _pinned_data_scope(workspace_id, run_id):
    """Read the run that created the pinned handoff, without writing to it."""
    scope = (workspace_id, run_id or "")
    selected = requested_run.set(scope)
    snapshot = studio_read.set(scope)
    try:
        yield
    finally:
        studio_read.reset(snapshot)
        requested_run.reset(selected)


#: The stops the agent may ask the researcher at (``phases``).
STOPS = frozenset(
    {
        phases.GOAL,
        phases.DOMAIN,
        phases.SENSITIVE,
        phases.ETHICS,
        phases.SESOI,
        ATTRIBUTE,
        ROW_ORDER,
        TIMING,
        VALUES,
    }
)
#: what a study may find of the difference the person asks about, and the answer it is kept as:
#: said without yes or no, which turn round with the way a hypothesis is written
Outcome = Literal["there_and_matters", "there_size_unclear", "not_there_or_too_small",
                  "not_settled", "not_answerable"]  # fmt: skip
OUTCOME: dict[Outcome, StudyAnswer] = {
    "there_and_matters": "yes", "there_size_unclear": "more_unclear_size",
    "not_there_or_too_small": "no", "not_settled": "inconclusive",
    "not_answerable": "not_answerable",
}  # fmt: skip
#: What the agent may settle (``question_settle``): a stop, a lead it does not pursue, or what
#: the data stage must still give.
Settles = Literal[
    "domain", "sensitive", "ethics", "attribute", "row_order", "timing", "values", "sesoi",
    "lead", "data_need",
]  # fmt: skip


#: how the assistant reads a passage on how the units were given; a word, since a model that has to
#: fill a yes or no wrote "no" beside the very passage that says they were drawn by lot
Drawn = Literal["", "at random", "not at random"]
#: When a column was measured (``logos_data.statements``), or that they were asked and cannot say
Measured = Literal["before_groups", "after_groups", "before_outcome", "after_outcome", "not_known"]


class Reply(Option):
    """An option of a stop, in the researcher's own language. ``reads_as``: at a yes-or-no stop
    (sensitive, row_order, attribute), what choosing it means. ``measured``: at timing, when that
    says the columns were measured. ``size``: at sesoi, the amount it names, its unit and where it
    comes from."""

    reads_as: Meaning | None = None
    measured: Measured | None = None
    size: Sesoi | None = None


#: The stops answered by yes or no: what an answer means is recorded with it (``Decision.reads_as``)
YES_NO = frozenset({phases.SENSITIVE, ROW_ORDER, ATTRIBUTE})
#: The stops whose decision is about one named item (a checklist item, a column, a hypothesis),
#: never the study as a whole.
NAMED = frozenset({phases.ETHICS, ATTRIBUTE, phases.SESOI, TIMING, VALUES})
#: What the agent does with the researcher's own words at a stop.
RECORD_ANSWER = (
    "read their words in the whole conversation, act on everything they ask or add, and record "
    "what they settle: question_write_purpose at goal, else question_settle with asked, this "
    "question"
)
#: What a recorded purpose asks for next: one question alone would pass over the others silently.
#: The assistant's own ideas come later, from what was found (``survey.IDEAS``).
EACH_ACTION = (
    "Where they named more than one thing they could do, or something they have seen, open a "
    "question for each that these rows can speak to, beside the one they asked for: they choose "
    "between them. Say which of them the rows cannot speak to, and what would."
)


#: How many papers a search shows at once; the rest are read page by page (question_read_papers).
SHOWN = 30
#: How many characters of a full text one read gives; the rest is read from ``next``.
READ_CHARS = 30_000
#: How many places of a word in a full text one read shows.
PLACES = 25
NO_ROWS = (
    "No data handoff is pinned, so there are no rows to analyse: work from the papers, or ask the "
    "researcher to accept a Data Link."
)
NOT_DATA = "Only a handoff of a Data Workspace holds rows to analyse: name one of those."


def _first(texts: list[Any], shown: int = 3) -> dict[str, Any]:
    """What a card says of a long list: how many, and the first few in words."""
    return {"count": len(texts), "first": [str(x) for x in texts[:shown]]}


async def _pdf_text(data: bytes) -> str:
    """A fetched PDF's text, read as the project's documents are (``context.pages_of``)."""
    pages = await asyncio.to_thread(context_engine.pages_of, "pdf", data)
    return "\n".join(p.text for p in pages)


async def fetch_fulltext(url: str) -> str:
    return await fulltext.fetch_sections(url, pdf_text=_pdf_text)


def _compact(paper: FoundPaper, code: str, status: str | None = None) -> dict[str, Any]:
    """A found paper as a list shows it: its title framed as text from outside."""
    out = {"id": paper.id, "title": frame(paper.title, code), "year": paper.year,
           "doi": paper.doi, "retracted": paper.retracted,
           "abstract": bool(paper.abstract), "open": bool(paper.open_at)}  # fmt: skip
    return out if status is None else {**out, "status": status}


def _read(paper: FoundPaper, code: str, status: str) -> dict[str, Any]:
    """A found paper as it is screened: its title and abstract framed (``logos_agent.framing``);
    the checks of a quote read the original, on the record."""
    return {**_compact(paper, code, status), "abstract": frame(paper.abstract, code),
            "type": paper.pub_type}  # fmt: skip


def _why(error: Exception) -> str:
    """A refusal in words: a field that does not hold by its name."""
    if isinstance(error, ValidationError):
        return "; ".join(
            f"{'.'.join(str(part) for part in e['loc'])}: {e['msg']}" for e in error.errors()
        )
    return str(error)


def _strings(value: Any) -> list[str]:
    """Every text a stored object holds, as a reader sees it: each value, and each field with its
    name (``timing_answered: false``)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        out = []
        for key, item in value.items():
            if not isinstance(item, dict | list | tuple):
                out += [f"{key}: {json.dumps(item, ensure_ascii=False)}", f"{key}: {item}"]
            out += _strings(item)
        return out
    if isinstance(value, list | tuple):
        return [s for v in value for s in _strings(v)]
    return [] if value is None else [str(value)]


async def _answer_holds(context, actor: Actor, items: list[Any]) -> None:
    """Evidence against an answer holds when its quote is found word for word in a project
    document or in a pinned input (the data stage's handoff)."""
    from management.workspace.turns import read_input_tool

    read = read_input_tool(context).fn
    for item in items:
        ref, quote = item["ref"], answer_check.plain(item["quote"])
        if not ref or not quote:
            raise Refused(f"evidence is a ref with a quote copied word for word: {item}")
        if ref.startswith(context_engine.DOC):
            text = await context_engine.document_text(context.app_state, context.workspace_id, ref)
        elif ref.startswith(context_engine.RECORD):
            raise Refused(
                f"{ref} is what was said in this study, not a source about it: cite a project "
                "document (doc:...) or the pinned data publication (input:...)"
            )
        else:
            result = await read(ref, topic=None, query=None, cursor=0)
            if not result.refs or result.refs[0].get("kind") != objects.DATA_HANDOFF:
                raise Refused("cite a project document or the pinned data publication")
            # the publication's overview, the whole of it, then each topic page after page
            pages = [result.data, (await read(ref, topic="publication", query=None, cursor=0)).data]
            for topic in result.data.get("topics") or {}:
                cursor: int | None = 0
                while cursor is not None:
                    page = (await read(ref, topic=topic, query=None, cursor=cursor)).data
                    pages.append(page)
                    cursor = page.get("next_cursor")
            # each page as the reader sees it: its fields, and the JSON it was sent as
            text = "\n".join(
                [s for page in pages for s in _strings(page)]
                + [json.dumps(page, ensure_ascii=False) for page in pages]
            )
        if quote not in answer_check.plain(text):
            raise Refused(f"the quote is not in {ref} word for word")


def _answer_tools(context, actor: Actor) -> list[ToolSpec]:
    from management.workspace.turns import read_input_tool  # it reads the kinds, this one too

    return [context_engine.search_tool(context), read_input_tool(context)]


#: What the critic of a question Workspace reads to check an answer of fact.
ANSWER_CHECK = answer_check.Checker(
    against="the selected documents (read_input with no id lists them; context_search) and any "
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
        async with study_reads(app_state, workspace.id) as db:
            record = await store.load(db, workspace)
        # the steps of the data stage stand in what was settled before (``settled.note``), with who
        # decided them and why; the critics, who do not read that, keep these lines
        lines = [
            x
            for x in data_view.settled(record, data_view.read(record, None, record.facts))
            if not x.startswith(data_view.CLEANED)
        ]
        held = (
            "## What is settled of this study's data (read by code from the record before each "
            "call; read the items behind it with read_input)\n" + "\n".join(f"- {x}" for x in lines)
            if record.facts is not None
            else ""
        )
        checks = await answer_check.open_text(app_state, workspace.id)
        return "\n\n".join(p for p in (held, checks) if p) or None

    return PhaseAccess(run, note=note)


class Settled(BaseModel):
    """One thing settled, and what it rests on."""

    stop: Settles
    subject: str = Field(
        default="",
        description="What it is about: the column (several recorded together, separated by "
        "commas), the outcome column at sesoi, the ethics item, the hypothesis or question, the "
        "lead, or the topic of the data handoff. Left out for domain, sensitive and row_order.",
    )
    choice: str = Field(
        default="",
        description="Your reading. At timing, when it was measured: before_groups (before anyone "
        "was given or chose the group compared), after_groups (after that, before the outcome), "
        "before_outcome (nothing says more), after_outcome or not_known (an answer like "
        "'I cannot tell', with its record). What must still be given at data_need. "
        "Left out for a lead, and where the researcher's own words are the answer.",
    )
    because: str = Field(description="What it rests on, and what would change it.")
    rests_on: Literal["source", "researcher", "assumed"] = Field(
        description="source: a document, the data handoff or your analysis shows it. researcher: "
        "they said it. assumed: nobody confirmed it; it is named so in the handoff."
    )
    ref: str = Field(
        default="",
        description="The document (doc:...), the pinned input, your run or a kept card: a source "
        "needs it, with quote. Or the decision id of the option the researcher chose at this stop. "
        "At timing and sesoi: record:<Workspace>:<number> of the settled lines, for what they "
        "said in any Workspace.",
    )
    quote: str = Field(default="", description="The passage of ref, word for word.")
    asked: str = Field(
        default="", description="Your question they answered in their own words, as you put it."
    )
    reads_as: Meaning | None = Field(
        default=None,
        description="At sensitive, row_order and attribute, what it means; open settles nothing.",
    )
    size: Sesoi | None = Field(
        default=None, description="At sesoi: the number, its unit and where it comes from."
    )


class Weighed(BaseModel):
    """Another open question the proposed one is set beside."""

    question_id: str
    why_not: str = Field(
        description="What it would teach and why it is not the main one; it goes on with the "
        "handoff as a direction of the study."
    )


class SizeThatMatters(Sesoi):
    """The smallest difference that would change the researcher's decision, put on the card of the
    question's choice: from the literature or what is at stake, never from the effect these data
    show."""

    said: str = Field(default="", description=f"When they gave it, {NAME_IT}.")


class NewPurpose(BaseModel):
    """The purpose as it would read after a change."""

    use: str = Field(description="What the answer is for, in the researcher's words.")
    if_a: str = ""
    if_b: str = ""


class SelectedPaper(BaseModel):
    """A paper that is itself a project document, its details copied word for word from it."""

    document_id: str = Field(description="Its id (doc:...); read_input with no id lists them.")
    title: str
    abstract: str = ""
    doi: str = ""
    reported_type: str = ""


class NewGap(BaseModel):
    """What the literature has not answered."""

    kind: GapKind
    text: str
    sources: list[str] = Field(
        description="The kept cards it rests on; for kind new, papers you set aside, by id."
    )
    scope: str = Field(description="The sources searched and up to when: it claims no more.")
    justification: GapJustification | None = Field(
        default=None,
        description="known: what the closest study did and found. open_problem: what it leaves "
        "open. contribution: how this study differs from it, and what that difference teaches; the "
        "researcher reads it when they choose the question, so in words of their trade.",
    )
    replaces: str = Field(default="", description="The gap this is a new wording of.")


class NotFound(BaseModel):
    """What this study needs of earlier work and no search gave."""

    need: Need
    searched: str = Field(description="How you looked: the words, the sources and what came back.")


class SameStudy(BaseModel):
    """Papers that report one study or one sample."""

    reports: list[str] = Field(description="The paper ids.")
    reason: str


class Criteria(BaseModel):
    """The review's criteria."""

    include: list[str] = Field(description="What a study must be to be kept.")
    exclude: list[str] = []
    review_kind: Literal["scoping", "rapid", "systematic", "exploratory", ""] = ""
    reason: str = Field(description="Why this kind of review, or why the criteria change.")
    stopping_rule: str = ""


class ColumnRole(BaseModel):
    """The columns that play one role in a question or a hypothesis."""

    role: str = Field(
        description="target; features; group and measure (compare); x and y (associate); target "
        "and predictors (predict); exposure and outcome (effect); covariates for what is held "
        "equal."
    )
    columns: list[str]


def _roles(given: list[ColumnRole] | None) -> dict[str, list[str]]:
    return {item.role: list(item.columns) for item in given or []}


def _own_source(record, ref: str) -> str | None:
    """What an analysis or a kept card of this study shows, to find a quote in; None when ``ref``
    is neither."""
    for run in record.items(Run):
        if run.id == ref:
            return answer_check.plain(json.dumps(run.output or {}, ensure_ascii=False))
    for card in cards.current(record):
        if card.id == ref and card.included and card.quote_checked:
            return answer_check.plain(card.quote)
    return None


def _settled(
    record, item: Settled, words: tuple[str, dict[str, Any]] | None, by: str, person: str
) -> list[Decision]:
    """The decisions one settled thing makes: what the researcher settled under their name, and
    what the assistant read in a source or assumed under its own, their words in the reason."""
    stop, subject, choice = item.stop, item.subject.strip(), item.choice.strip()
    asked = str(words[1].get("subject") or "") if words else ""
    subject = subject or asked
    if stop in NAMED and not subject:
        raise ValueError("name its subject: the column, the item or the hypothesis")
    item = item.model_copy(update={"because": item.because.strip() or NO_REASON})
    if stop == phases.ETHICS and subject not in ethics.KEYS:
        raise ValueError(f"subject is one of {list(ethics.KEYS)}")
    if stop in YES_NO and item.reads_as is None:
        raise ValueError("reads_as: yes, no or open")
    if item.rests_on == "researcher" and words is None and stop not in ("lead", "data_need"):
        theirs = next((d for d in record.items(Decision) if d.id == item.ref and d.known
                       and not d.by.startswith("agent:") and d.stop == stop), None)  # fmt: skip
        if theirs is None or (stop in NAMED and theirs.subject != subject):
            raise ValueError("copy your question they answered in asked, or give in ref the "
                             f"decision of the option they chose at {stop} on {subject or stop}; "
                             "what they did not say is assumed")  # fmt: skip
        if stop in YES_NO and data_view.meaning(theirs) != item.reads_as:
            raise ValueError(f"the researcher's answer reads {data_view.meaning(theirs)}")
    if stop == "lead":
        known = data_view.leads(record)
        if subject not in known:
            raise ValueError(f"{subject} is no lead of the data handoff: one of {sorted(known)}")
        return [record.append(Decision(
            stop=data_view.LEAD, subject=subject, by=by, choice="not_pursued",
            reason=item.because.strip(),
        ))]  # fmt: skip
    if stop == "data_need":
        if record.data_handoff is None:
            raise ValueError("no data handoff is pinned: there is no data stage to ask")
        ref = store.read_facts(record, "overview", None, 0)["ref"]
        return [record.append(Decision(stop=REQUEST_BACK, subject=ref, choice=choice,
                                       reason=item.because.strip(), by=by))]  # fmt: skip
    if words is not None and item.rests_on == "researcher":
        return [record.append(Decision(
            stop=stop, subject=subject or stop, choice=words[0], reason=item.asked,
            by=person, reads_as=item.reads_as,
        ))]  # fmt: skip
    if not choice:
        raise ValueError("choice: say what you read or decided")
    reason = item.because.strip()
    if words is not None:
        reason += f" (asked {item.asked!r}, the researcher said {words[0]!r})"
    if item.ref:
        reason += f" [{item.ref}]" + (f": {item.quote.strip()}" if item.quote.strip() else "")
    return [record.append(Decision(
        stop=stop, subject=subject or stop, choice=choice, reason=reason, by=by,
        based_on=[item.ref] if item.ref.startswith("decision-") else [],
        known=item.rests_on != "assumed", reads_as=item.reads_as,
    ))]  # fmt: skip


def _is_stated(item: Settled) -> bool:
    """Whether it is known of the whole study (``statements``), not decided in this Workspace."""
    return item.stop == TIMING or (item.stop == phases.SESOI and item.size is not None)


def _value(measured: str) -> str | None:
    if measured not in (*MOMENTS, "not_known"):
        raise Refused(f"choice is one of {', '.join(MOMENTS)}, not_known")
    return None if measured == "not_known" else measured


def _amount(size: Sesoi) -> dict[str, Any]:
    recorded = {"as_recorded": True} if size.as_recorded else {}
    return {"amount": size.value, "unit": size.metric, **recorded}


def question_toolkit(context) -> list[ToolSpec]:
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")
    by = f"agent:{context.role}"

    async def overview() -> dict[str, Any] | None:
        from management.workspace.question.reading import gathered

        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
        return (await gathered(context.app_state, workspace, actor))["overview"]

    async def run(work) -> tuple[Any, list[dict[str, Any]]]:
        """Run ``work(record, data)`` on the record, with the data stage's readiness; a refusal of
        the core goes back to the agent."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            data_ws = await store.draft_data_source(db, workspace)
        readiness = await store.readiness_of(context.app_state, data_ws, actor)
        async with study_writes(context.app_state, context.workspace_id) as db:
            record = await store.load(db, workspace)
            try:
                result = work(record, data_view.read(record, readiness, record.facts))
            except ValueError as error:
                raise Refused(_why(error)) from error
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

    async def each(items: list[tuple[str, Any]]) -> tuple[list[Any], list[dict[str, str]], Any]:
        """Run each ``(what, work)`` on the record in one write: what each made, what was not saved
        with why, and the refs. One that does not hold never costs the others."""
        made: list[Any] = []
        missed: list[dict[str, str]] = []

        def work(record, data):
            for what, one in items:
                try:
                    made.append(one(record, data))
                except (ValueError, Refused) as error:
                    missed.append({"what": what, "why": _why(error)})

        _, refs = await run(work)
        if missed and not made:
            raise Refused("; ".join(f"{m['what']}: {m['why']}" for m in missed))
        return made, missed, refs

    async def card_state(db, workspace):
        current = await runs.open_run(db, workspace.id)
        if current is None:
            raise Refused("no Run is open: the researcher starts one, then this can be decided")
        record = await store.load(db, workspace)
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

    async def state_all(db, about: dict[str, Any], aspect, who: Actor, **origin) -> list[Statement]:
        """Write what is known of each subject of ``about``."""
        return [await state(db, context.workspace_id, who, subject, aspect, value, **origin)
                for subject, value in about.items()]  # fmt: skip

    async def stated(item: Settled) -> dict[str, Any]:
        """One thing known of the study, written with where its words are: a record the assistant
        names, a source whose quote was checked, or its own assumption."""
        if item.stop == TIMING:
            columns = data_view.timing_columns(item.subject)
            held = await look(lambda r: data_view.read(r, None, r.facts).columns)
            if unknown := [c for c in columns if held and c not in held]:
                raise Refused(f"{unknown} are not columns of the data version")
            if not columns:
                raise Refused("name its subject: the column")
            about, aspect = dict.fromkeys(columns, _value(item.choice.strip())), "timing"
        else:
            outcome = await look(lambda r: proposals.outcome_of(
                r, item.subject.strip(), data_view.read(r, None, r.facts).columns))  # fmt: skip
            if outcome is None:
                raise Refused("name its subject: the outcome column")
            about, aspect = {outcome: _amount(item.size)}, "size_that_matters"
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            record = document = None
            if item.rests_on == "researcher":
                record = await said_in(db, workspace, item.ref) or await said_in(
                    db, workspace, item.asked
                )
            elif item.rests_on == "source":
                document = (item.ref, item.quote.strip())
            made = await state_all(db, about, aspect, actor, record=record, document=document,
                                   because=item.because.strip())  # fmt: skip
        return {"stop": item.stop, "subject": ", ".join(about), "kept_as": made[0].status,
                "value": made[0].value,
                **({} if record or item.rests_on != "researcher" else {"note": (
                    "no record of their words was named, so it is your assumption; to keep it as "
                    f"theirs, settle it again with {NAME_IT}")})}  # fmt: skip

    async def apply_card(tool_name: str, work, then=None) -> Result:
        """``then``: what is written with the decision, in the same transaction."""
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
                raise Refused(f"the study changed after this card: call {tool_name} again")
            try:
                subject = work(record, data_view.read(record, None, record.facts), key)
                refs = await store.flush(
                    db, workspace, record, Actor("user", context.user_id, None)
                )
                if then is not None:
                    await then(db, workspace)
            except (ValueError, RecordMoved) as error:
                raise Refused(str(error)) from error
        done = "the researcher agreed to this card and it is written down; it is not asked again"
        return Result({"id": subject.id, "agreed": done}, refs=refs)

    async def choose_preview(
        question_id: str,
        reason: str,
        weighed: list[Weighed] | None = None,
        size: SizeThatMatters | None = None,
    ) -> Result:
        # who chooses is told what earlier studies found: the card waits for them to be read
        await survey.made_for(context, question_id)

        def build(record):
            options = proposals.questions(record)
            selected = proposals.find(record, question_id)
            current = next((q for q in options if q.main and q.chosen_by), None)
            why_not = {w.question_id: w.why_not for w in weighed or []}
            purpose, known = (
                framing.purpose(record),
                studies.known_said(record, selected, _amount(size) if size else None),
            )
            # the kept studies each question takes in, and those none takes in, beside the choice
            papers, untaken = synthesis.papers_of_questions(record, options)
            # what the reviewer of the open questions found on each, and nobody closed
            seen = {i for reading in phases.readings(record) for i in reading.on}
            stand = [p for p in phases.review_points(record) if not p.closed]

            def reviewed(q):
                if q.id not in seen:
                    return None
                return {"points": [p.row() for p in stand if p.where == q.id]}

            return {
                # what the card shows; the rest is there for who opens it
                "brief": {
                    "if_you_agree": "The study answers this question. The others are kept as "
                    "ideas for later, and you can still change your mind before the plan.",
                    "if_you_do_not": "No question is chosen; name another, or say what is missing.",
                    "question": selected.text,
                    # their own words: what they hoped for that the question leaves aside
                    "answer_is_for": purpose.use if purpose else None,
                    "why_it_matters": selected.why_it_matters,
                    "reason": reason.strip() or NO_REASON,
                    **({"what_is_known": known} if known else {}),
                    "closest_studies": studies.closest_said(record, selected),
                    "weighed": [
                        {
                            "id": q.id,
                            "question": q.text,
                            # where the assistant says that a direction is its own idea
                            "why_it_matters": q.why_it_matters,
                            "why_not": why_not.get(q.id) or NO_REASON,
                        }
                        for q in options
                        if q != selected
                    ],
                    # what was thought of and no hypothesis took up yet: the unusual ones come
                    # last, so three would hide them
                    "ideas_so_far": _first(
                        [c["statement"] for c in hypothesis_candidates.ungrown(record)], shown=10
                    ),
                    "size": size.model_dump() if size else None,
                    "doubts_of_the_reviewer": _first(
                        [p["text"] for p in (reviewed(selected) or {}).get("points", [])]
                    ),
                },
                "current": current.model_dump() if current else None,
                "proposed": {
                    **selected.model_dump(),
                    "papers": papers.get(selected.id, []),
                    "challenge": reviewed(selected),
                },
                "alternatives": [
                    {
                        "id": q.id,
                        "text": q.text,
                        "refs": q.refs,
                        "papers": papers.get(q.id, []),
                        "challenge": reviewed(q),
                        "why_not": why_not.get(q.id, ""),
                    }
                    for q in options
                    if q != selected
                ],
                "papers_no_question_takes_in": untaken,
                "purpose": purpose.model_dump() if purpose else None,
                "reason": reason,
                "size": size.model_dump() if size else None,
            }

        return await preview_card(build)

    async def refused_choice(arguments) -> str | None:
        """A question that is not a current version is refused at once, naming the current one:
        no card is asked for a choice that cannot hold."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            record, _ = await card_state(db, workspace)
        try:
            chosen = proposals.find(record, str(arguments.get("question_id", "")))
        except ValueError as error:
            return str(error)
        # the researcher chooses among every open question: the card says of each why it is not the
        # one proposed. One open question alone is a valid state, never a reason to invent another
        others = {q.id: q for q in proposals.questions(record) if q.id != chosen.id}
        try:
            weighed = [Weighed.model_validate(w) for w in arguments.get("weighed") or []]
        except ValueError as error:
            return f"weighed: {error}"
        if unknown := [w.question_id for w in weighed if w.question_id not in others]:
            return f"{unknown} are not other open questions: one of {sorted(others)}"
        return None

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        preview=choose_preview,
        refuses=refused_choice,
        title="Choose the main research question",
    )
    async def question_request_choose(
        question_id: str,
        reason: str,
        weighed: list[Weighed] | None = None,
        size: SizeThatMatters | None = None,
    ) -> Result:
        """Ask the researcher to choose the main question, once the data, your analyses and what is
        known (question_survey) stand side by side: the one whose answer they would decide on,
        among those these rows can answer. A way of working it out that they mentioned ("just
        compare the averages") is about the method: when it would mislead the decision, recommend
        the comparison that serves their goal and say why the two differ. The card shows the
        closest studies and what the survey concludes (settled, the difference to expect beside the
        one that matters, what else they could ask): tell them in your message, in a sentence, what
        that means for their choice. It also shows the first ideas you drafted: say in a sentence
        that they may follow one of them or tell you their own. ``reason`` is read by someone who
        may never have studied research: what each question would tell them about what they want to
        decide, without column names or terms of statistics. Hold every question to the same test.
        When your own analysis shows that a relation differs between kinds of people or cases, the
        average over all of them may describe none: recommend the question that keeps them apart,
        or say in ``reason`` what the average would hide. ``size``: for a question that compares
        or predicts, settled on the same card; a suggestion they let stand stays yours."""
        weighed = list(weighed or [])
        arguments = {"question_id": question_id, "weighed": [w.model_dump() for w in weighed]}
        if why := await refused_choice(arguments):
            raise Refused(why)

        def work(record, data, key):
            person = str(context.user_id)
            chosen = proposals.choose(
                record, data, question_id, by=person, reason=reason,
                why_not={w.question_id: w.why_not for w in weighed}, approval_key=key,
            )  # fmt: skip
            return chosen

        async def with_its_size(db, workspace):
            record = await said_in(db, workspace, size.said)
            about = proposals.outcome_of(await store.load(db, workspace), question_id) or STUDY
            await state_all(db, {about: _amount(size)}, "size_that_matters", actor,
                            record=record, because=size.source)  # fmt: skip

        return await apply_card("question_request_choose", work, size and with_its_size)

    def changed_question(text, done_when, unit, population, targets, drawn) -> dict[str, Any]:
        given = {"text": text, "done_when": done_when, "unit": unit, "population": population}
        given = {k: v.strip() for k, v in given.items()} | {"targets": _roles(targets)}
        return given | ({"drawn": drawn == "at random"} if drawn else {})

    def change(record, question: dict[str, Any], purpose: NewPurpose | None):
        """What a change card would change of the chosen question and of the purpose."""
        data = data_view.read(record, None, record.facts)
        main = next((q for q in proposals.questions(record) if q.main and q.chosen_by), None)
        old, changed = None, {}
        if any(question.values()) or "drawn" in question:
            if main is None:
                raise ValueError("no main question is chosen: change an open one with "
                                 "question_propose (replaces)")  # fmt: skip
            old, changed = proposals.correction(record, data, main.id, **question)
        held = framing.purpose(record)
        if purpose is not None and held is None:
            raise ValueError("no purpose is recorded: write it with question_write_purpose")
        if purpose is None and not changed:
            raise ValueError("give the fields of the question that change, or the new purpose")
        return old, changed, held

    async def change_preview(
        reason: str,
        text: str = "",
        done_when: str = "",
        unit: str = "",
        population: str = "",
        targets: list[ColumnRole] | None = None,
        drawn: Drawn = "",
        purpose: NewPurpose | None = None,
    ) -> Result:
        given = changed_question(text, done_when, unit, population, targets, drawn)

        def build(record):
            old, changed, held = change(record, given, purpose)
            brief: dict[str, Any] = {
                "if_you_agree": "The study goes on with what is written here; what was built on "
                "the question goes on with it.",
                "if_you_do_not": "Everything stays as it was.",
                "what_was_wrong": reason.strip() or NO_REASON,
            }
            if old is not None:
                brief["question"] = changed.get("text") or old.text
                # who chose from the list, before the survey ended, saw no card that told them
                if known := studies.known_said(record):
                    brief["what_is_known"] = known
            if "targets" in changed:
                brief["columns"] = {r: ", ".join(c) for r, c in changed["targets"].items()}
            if "drawn" in changed:
                brief["given_at_random"] = "yes" if changed["drawn"] else "no"
            if purpose is not None:
                brief["purpose_now"], brief["purpose_after"] = held.use, purpose.use
            return {
                "brief": brief,
                "current": {
                    **({k: getattr(old, k) for k in changed} if old is not None else {}),
                    **({"purpose": held.model_dump()} if purpose is not None else {}),
                },
                "proposed": {
                    **changed,
                    **({"purpose": purpose.model_dump()} if purpose is not None else {}),
                },
                "reason": reason,
            }

        return await preview_card(build)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        preview=change_preview,
        title="Change what was chosen",
    )
    async def question_request_change(
        reason: str,
        text: str = "",
        done_when: str = "",
        unit: str = "",
        population: str = "",
        targets: list[ColumnRole] | None = None,
        drawn: Drawn = "",
        purpose: NewPurpose | None = None,
    ) -> Result:
        """Ask the researcher to approve a change of the chosen main question, or of the purpose
        they stated, on one card for all that changes: a scope wider than the rows can show, a
        method named for what it is not, a column left out, an answer nobody computes. Only for
        what would mean something else to them; a further check goes to the design, and a repair of
        a hypothesis is its next version. Give the fields that change, and in ``reason`` what was
        wrong and what shows it, in their words; ``drawn`` "not at random" when the source does not
        say the units were drawn at random after all. The purpose is theirs: ask to change it only
        when they said something that changes it, never to fit it to what the evidence covers. The
        question stays chosen and its hypotheses go on with it."""
        given = changed_question(text, done_when, unit, population, targets, drawn)

        def work(record, data, key):
            _, changed, held = change(record, given, purpose)
            person = str(context.user_id)
            made = None
            if purpose is not None:
                made = framing.write_purpose(
                    record, use=purpose.use, if_a=purpose.if_a, if_b=purpose.if_b,
                    users=held.users, by=person,
                )  # fmt: skip
                record.append(Decision(
                    stop="refocus", subject=made.id, choice=purpose.use, reason=reason,
                    by=person, approval_key=key, based_on=[held.id],
                ))  # fmt: skip
            if changed:
                main = next(q for q in proposals.questions(record) if q.main and q.chosen_by)
                made = proposals.correct(record, data, main.id, by=person, reason=reason,
                                         approval_key=key, **changed)  # fmt: skip
            return made

        return await apply_card("question_request_change", work)

    async def searched(method: str, columns: list[str]) -> Result:
        from logos_data.objects import Look

        from management.workspace import kinds
        from management.workspace.record import parse

        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            held = await store.load(db, workspace)
        source, version = held.data_workspace, (held.facts or {}).get("version")
        if source is None or not held.pinned or version is None:
            raise Refused(NO_ROWS)

        mine = kinds.kind_of(source.kind).mine
        if mine is None:
            raise Refused(NOT_DATA)
        clean = held.clean_version or version
        with _pinned_data_scope(source.id, held.data_source_run_id):
            found, lines = await mine(context.app_state, source.id, clean, method, columns, actor)
        kept = [item for item in map(parse, lines) if isinstance(item, Run | Look)]
        run_ids = [item.id for item in kept if isinstance(item, Run)]
        _, refs = await run(lambda record, _data: [record.append(item) for item in kept])
        out = {"run": run_ids[-1] if run_ids else None, **found}
        return Result(out, refs=refs, words=_strings(out))

    @tool(
        reads_outcome=True,
        changes_data=False,
        decision=False,
        title="Run code on the exploration rows",
    )
    async def question_run_code(
        columns: list[str],
        code: str = "",
        comparisons: int = 1,
        purpose: str = "",
        continues: str = "",
        method: Literal["subgroups", "clusters", "components", "rules", ""] = "",
    ) -> Result:
        """Your notebook on the exploration rows of the pinned data version, in any phase: python
        you write (``code``), one step a call, or one of the data stage's searches (``method``):
        subgroups (where the outcome differs from the rest, tested with Benjamini-Hochberg over
        all; not for whom a factor matters more: write that model yourself), clusters, components
        or rules (the outcome never read).

        Work as a careful analyst would: look at the data before you model it, take further what
        the data handoff left open and look for what it did not, run the comparison a question asks
        beside the simplest baseline on the same rows, and follow up what surprises you until you
        know whether it is the data or your code. Size what you found: its interval, and how small
        a difference the rows held out could tell from noise. Its run id grounds a question or a
        hypothesis.

        ``exploration.parquet`` in the working directory holds ``columns`` and the outcome, after
        the data stage's approved steps, in the rows' order; pandas, scikit-learn, scipy and
        statsmodels are there, no network, five minutes for a step with those it continues: a step
        that runs to the limit is lost, so start a resampling small. Fit transformations inside the
        training fold, test later rows on a model fit on earlier ones when the order matters, and
        leave out a column known only after the outcome. Print one JSON object on the last line,
        every number under its name.

        ``continues``: the run_id of an earlier step, whose variables, tables and models are still
        there. ``comparisons``: how many contrasts the step computes, for the look ledger.
        ``purpose``: what it informs. Every run is a look: a hypothesis on these columns is stated
        after looking and is confirmed only on the rows held out, which nothing here reads."""
        # code given beside a method is what they mean to run: it is never dropped in silence
        if method and not code.strip():
            return await searched(method, columns)
        from logos_agent.sandbox import feedback
        from logos_data.objects import Look
        from logos_dataset.runs import add_run

        from management.workspace import kinds, notebook, sandbox
        from management.workspace.exposure import OPEN, scope_of
        from management.workspace.record import parse

        if not code.strip() or not (columns or continues):
            raise Refused("give code and the columns it reads, or a method and its columns")
        comparisons = max(1, comparisons)  # reading the columns is one look, whatever it computes
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            held = await store.load(db, workspace)
            source, version = held.data_workspace, (held.facts or {}).get("version")
            clean = held.clean_version or version
            if source is None or not held.pinned or version is None:
                raise Refused(NO_ROWS)
            # the output answers to the data's own exposure, not to this Workspace's
            min_cell = kinds.kind_of(source.kind).min_cell
            if min_cell is None:
                raise Refused(NOT_DATA)
            with _pinned_data_scope(source.id, held.data_source_run_id):
                least = await min_cell(context.app_state, db, source.id)
                open_ = await scope_of(db, source) == OPEN
        rows = kinds.kind_of(source.kind).rows
        if rows is None:
            raise Refused(NOT_DATA)
        found = sandbox.client_and_options(context.app_state)
        if found is None:
            raise Refused("No sandbox is available: the comparison stays a check for design.")
        read, earlier = list(dict.fromkeys(columns)), ""
        if continues:
            step = next((r for r in held.items(Run) if r.id == continues), None)
            if step is None or step.execution_status != "succeeded" or version not in step.based_on:
                raise Refused(
                    f"{continues} is not a step that ran here on this data version: continue one "
                    "that succeeded, or start afresh"
                )
            earlier = step.command
            looked = [c for look in held.items(Look) if step.id in look.based_on
                      for c in look.columns]  # fmt: skip
            facts = held.facts or {}
            named = facts.get("outcome")
            outcomes = {named.get("column") if isinstance(named, dict) else named} | {
                c for c, role in (facts.get("roles") or {}).items() if role == "outcome"
            }
            read = [c for c in dict.fromkeys([*looked, *read]) if c not in outcomes]
        whole = f"{earlier}\n{code}" if earlier else code
        with _pinned_data_scope(source.id, held.data_source_run_id):
            given = await rows(context.app_state, source.id, clean, read, comparisons, actor)
        open_ = open_ and not given["limited"]
        policy = sandbox.disclosure(least, open_=open_)
        tables = {"exploration.parquet": hashlib.sha256(given["table"]).hexdigest()}
        before = next(
            (r for r in held.items(Run) if r.command == whole and r.tables == tables
             and r.execution_status == "succeeded"), None,
        )  # fmt: skip
        if before is not None and not given["limited"]:
            return Result({"run_id": before.id, "output": before.output,
                           "note": "already ran: this is the result of the same code"})  # fmt: skip
        started = time.monotonic()
        done = await notebook.run_step(sandbox, found, given, earlier, code, policy)

        def keep(record, _data):
            made = add_run(
                record, command=whole, image=sandbox.image(found), version_id=version,
                tables=tables,
                execution_status=done.execution_status, output_status=done.output_status,
                reason_code=done.reason_code, exit_code=done.exit_code, output=done.output,
                reads_outcome=True,
            )  # fmt: skip
            # the look is this study's own, numbered on its own ledger: two runs are two looks
            for item in map(parse, given["lines"]):
                if isinstance(item, Look):
                    record.append(Look(**{
                        **item.model_dump(exclude={"id"}), "sequence": record.count(Look),
                        "based_on": [*item.based_on, made.id],
                    }))  # fmt: skip
            return made

        made, refs = await run(keep)
        out = {
            **feedback(done, made.id, policy),
            "rows": given["rows"],
            "outcome": given["outcome"],
            "positive_class": given["positive"],
            # a code the data stage cleared is no longer in the rows: look for its flag instead
            "already_applied": [data_view.cleaned(step) for step in given["cleaning"]],
            "columns_it_added": given["added_columns"],
            # what the step took of its time, the steps it continues replayed with it: size the
            # next one to what is left, or start afresh
            "seconds": round(time.monotonic() - started),
            "limit_seconds": notebook.CODE_SECONDS,
        }
        return Result(out, refs=refs, words=_strings(out))

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Settle what the study rests on",
    )
    async def question_settle(items: list[Settled]) -> Result:
        """Record what you settled, several at once, each with what it rests on. Find it out first:
        most of it stands in the documents, the data handoff or the columns themselves. What the
        researcher answered in their own words is recorded here too, as what it means in the whole
        conversation. What nobody confirmed goes on as your reading (``rests_on`` assumed) and the
        handoff names it.

        timing: whether a column is known when the prediction is made (one they plan, set or read
        from an earlier release is); after_outcome needs a reason it could not be known; when it is
        close, take before_outcome and check that your result holds without it. sensitive: personal
        data or a vulnerable group; yes unless the sources show otherwise. ethics: each item of the
        checklist (purpose, identify, harm, overreach, transparency). attribute: a column nobody
        can change. values: what recorded values that look wrong mean. sesoi: the smallest
        difference that would change the decision, with ``size``. What they said of timing or of
        the size, here or in another Workspace, stands above what you assume: name where they said
        it (``asked`` or ``ref``). lead: why a
        lead of the data handoff is not pursued, when the reason is worth a reader's time (code
        lists the others). data_need: what the data stage must still give; it goes with the
        handoff as a request back."""
        words: dict[int, tuple[str, dict[str, Any]]] = {}
        failed: dict[int, str] = {}
        for n, item in enumerate(items):
            try:
                sourced = item.rests_on == "source" and item.stop not in ("lead", "data_need")
                theirs = _is_stated(item) and item.rests_on == "researcher"  # its record is named
                if sourced or (item.quote.strip() and not theirs):
                    own = await look(lambda r, ref=item.ref: _own_source(r, ref))
                    if own is None:
                        held = [{"ref": item.ref, "quote": item.quote}]
                        await _answer_holds(context, actor, held)
                    elif not (said := answer_check.plain(item.quote)) or said not in own:
                        raise Refused(f"copy in quote, word for word, what {item.ref} shows")
                if item.asked.strip() and not _is_stated(item):
                    given = await ask_flow.own_words(
                        context.app_state, context.workspace_id, item.asked
                    )
                    if given is None:
                        raise Refused(
                            "the researcher gave no answer in their own words to "
                            f"{item.asked!r}: copy your question as you put it"
                        )
                    words[n] = given
            except Refused as error:
                failed[n] = str(error)

        def one(n: int, item: Settled):
            def work(record, data):
                if n in failed:
                    raise ValueError(failed[n])
                return _settled(record, item, words.get(n), by, str(context.user_id))

            return f"{item.stop} {item.subject}".strip(), work

        known_now = []
        for n, item in enumerate(items):
            if _is_stated(item) and n not in failed:
                try:
                    known_now.append(await stated(item))
                except Refused as error:
                    failed[n] = str(error)
        rest = [one(n, item) for n, item in enumerate(items) if n in failed or not _is_stated(item)]
        made, missed, refs = [], [], []
        if rest:
            try:
                made, missed, refs = await each(rest)
            except Refused as error:
                if not known_now:
                    raise
                missed = [{"what": "the others", "why": str(error)}]
        return Result(
            {
                "settled": [
                    *known_now,
                    *({"decision": d.id, "stop": d.stop, "subject": d.subject, "choice": d.choice,
                     "assumed": not d.known} for several in made for d in several),
                ],
                **({"not_saved": missed} if missed else {}),
            },
            refs=refs,
        )  # fmt: skip

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Read the settled data")
    async def question_read_data(part: str = "") -> Result:
        """What the data stage settled, and its handoff (``package``): the dictionary,
        every finding with its numbers, the patterns, the subgroups and rules its mining kept, the
        looks, limits, timing and the directions it left; each item's id is what a question rests
        on (refs), and read_input gives an item whole. ``part``: the one you
        need, by its name here or in ``package``; empty reads it whole, which is long."""

        def work(record, data):
            return {
                "mode": (record.question_intake or {}).get("mode"),
                "pin_status": record.pin_status,
                "pin_reason": record.pin_reason,
                "version": data.version,
                "readiness": data.readiness,
                "publication": (record.facts or {}).get("publication"),
                "columns": sorted(data.columns),
                "domain": data.domain,
                "domain_known": data.domain_known,
                "understanding": (record.facts or {}).get("context"),
                "package": data_view.package_map(record),
                "leads_unused": data_view.unused_leads(record),
                "issues": [
                    {
                        "kind": i.kind,
                        "columns": list(i.columns),
                        "counts": short_levels(i.counts),
                    }
                    for i in data.issues
                ],
                "skipped_checks": sorted(data.skipped),
                "row_order_verified": data.order_verified,
                "row_order_source": data.order_source,
                "timing": {
                    c: {"when": IN_WORDS[s.value], "status": s.status, "words": s.words}
                    for c, s in data.timing.items()
                },
            }

        found, _ = await run(work)
        parts = found["package"] | found
        if part and part not in parts:
            raise Refused(f"no part {part}: one of {', '.join(parts)}")
        return Result({part: parts[part]} if part else found)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Record the purpose")
    async def question_write_purpose(
        use: str, confirmed: bool, if_a: str = "", if_b: str = "", users: str = "",
        a_when: list[Outcome] | None = None, b_when: list[Outcome] | None = None,
    ) -> Result:  # fmt: skip
        """Record what the answer is for (``use``, for ``users``) and what answer A and answer B
        each lead to, in the researcher's words, as soon as their brief, the data stage or an answer
        says it; leave blank what nobody said. ``confirmed``: they said it; false for the goal you
        find most useful from what the table holds: the study goes on with it as your proposal,
        open to every kind of question. The same action for A and B is kept and shown as a
        warning. ``a_when`` and ``b_when``: what the study finds of the difference they ask
        about that leads to A and to B, by what they said; without them the report prints both
        actions."""
        ties = [[OUTCOME[x] for x in when or []] for when in (a_when, b_when)]

        def write(r, _d):
            old = framing.purpose(r)
            filled = old is not None and all(
                not was or was == now
                for was, now in ((old.use, use), (old.if_a, if_a), (old.if_b, if_b))
            )
            if (
                old is not None
                and not filled
                and any(q.main and q.chosen_by for q in r.items(Question))
            ):
                raise ValueError(
                    "the main question was chosen for the purpose on record: propose the change "
                    "with question_request_change (purpose)"
                )
            same = old is not None and (old.if_a, old.if_b) == (if_a, if_b)
            return framing.write_purpose(
                r, use=use, if_a=if_a, if_b=if_b, users=users, by=by, confirmed=confirmed,
                a_when=ties[0] or (old.a_when if same else []),
                b_when=ties[1] or (old.b_when if same else []),
            )  # fmt: skip

        made, refs = await run(write)
        return Result(
            {"purpose": made.id, "same_action": made.same_action, "next": EACH_ACTION},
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
            raise Refused("This Run uses only the sources selected in its intake: read those.")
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
        plan = await look(studies.protocol)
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
                "papers": [_compact(p, code) for p in records],
                "per_query": report.per_query,
                "errors": report.errors,
            }

        def work(record, _data):
            seen = set(studies.found(record))
            made = studies.log_search(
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
            **({"most_cited_of": report.held} if report.held else {}),
            "per_query": report.per_query,
            "errors": report.errors,
        }

    def offered(record, proposal_id: str, paper_ids: list[str]) -> tuple[ProposedSources, list]:
        """The proposal and the papers of it asked for, or why there is nothing to approve."""
        if (record.question_intake or {}).get("public_sources") != "propose_first":
            raise Refused("This Run takes no proposed sources: use the papers it has.")
        proposal = next((p for p in record.items(ProposedSources) if p.id == proposal_id), None)
        if proposal is None:
            raise Refused("No such proposal in this Run: search again for one.")
        selected = [p for p in proposal.records if p.id in paper_ids]
        if not selected or {p.id for p in selected} != set(paper_ids):
            held = ", ".join(p.id for p in proposal.records)
            raise Refused(f"Choose the paper ids this proposal offers: {held}")
        return proposal, selected

    async def preview_sources(proposal_id: str, paper_ids: list[str]) -> Result:
        proposal, selected = await look(lambda r: offered(r, proposal_id, paper_ids))
        papers = [_compact(p, code) for p in selected]
        brief = {
            "looked_for": "; ".join(proposal.queries),
            "reason": proposal.trace.get("purpose") or NO_REASON,
            "if_you_agree": "These papers join the review: they are read and may be cited.",
            "if_you_do_not": "None is added, and the review goes on with the papers it has.",
        }
        return Result({"brief": brief, "papers": papers}, words=_strings([brief, papers]))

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
            proposal, selected = offered(record, proposal_id, paper_ids)
            existing = next(
                (
                    r
                    for r in record.items(SearchRun)
                    if proposal.id in r.based_on and set(r.papers) == set(paper_ids)
                ),
                None,
            )
            return existing or studies.log_search(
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

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Search the literature")
    async def question_search_literature(
        queries: list[str] | None = None,
        against: str = "",
        dois: list[str] | None = None,
        citations_of: list[str] | None = None,
        documents: list[SelectedPaper] | None = None,
        limit: int = 25,
        year_min: int = 0,
    ) -> Result:
        """Find papers and put them on the record: by ``queries`` (one idea each, a few key
        terms, in the words a researcher of the field would put in a title: the measure, the
        mechanism, the kind of intervention, not this study's own situation; arXiv matches every
        word, so send it two or three words, or write its own OR),
        by ``dois`` (papers the researcher or a document named, the data's own paper), by following
        the references and later citations of papers found (``citations_of``), or from project
        ``documents`` that are papers themselves. ``against``: only when every query looks for
        results that overturn a claim, that claim. ``limit``: papers per query from each source.
        ``per_query``: what each source gave to each query.
        Returns the papers new to this review in the order the sources rank them, each source and
        query in turn; question_read_papers gives them with their abstracts in that order, the
        ``more`` left out here too. Citations come most cited first, ``most_cited_of`` how many the
        source holds. Never cite a study that is not found here."""
        out: list[dict[str, Any]] = []
        if not (queries or dois or citations_of or documents):
            raise Refused("give queries, dois, citations_of or documents")
        public = bool(queries or dois or citations_of)
        policy = await public_policy() if public else ""
        for paper in documents or []:
            out.append(await registered(paper))
        if not public:
            return Result({"searches": out})
        literature = await literature_of(context.app_state, context.workspace_id)
        if queries:
            report, filters = await literature.search(
                queries, limit=max(1, limit), year_min=max(0, year_min)
            )
            out.append(await logged(
                report, list(queries), policy, target=against, filters=filters,
                purpose="counterevidence" if against.strip() else "map",
            ))  # fmt: skip
        if wanted := [d.strip() for d in dois or [] if d.strip()]:
            report = await literature.lookup(wanted)
            made = await logged(report, [f"doi:{d}" for d in wanted], policy, purpose="lookup")
            got = {normalise_doi(p.doi) for p in report.papers if p.doi}
            made["not_found"] = [d for d in wanted if normalise_doi(d) not in got]
            out.append(made)
        if citations_of:
            found = await look(studies.found)
            if unknown := [i for i in citations_of if i not in found]:
                raise Refused(f"no search of this review found {unknown}: name papers by the ids "
                              "question_read_papers lists")  # fmt: skip
            seeds = [(i, found[i].doi) for i in citations_of if found[i].doi]
            left = [i for i in citations_of if not found[i].doi]
            if seeds and literature.follows_citations:
                ways: list[Literal["references", "cited_by"]] = ["references", "cited_by"]
                report = await literature.chase(seeds, ways, limit=max(1, limit))
                made = await logged(report, [f"{d}:{i}" for i, _ in seeds for d in ways], policy,
                                    purpose="citations", filters={"limit": limit})  # fmt: skip
            else:
                made = {"papers": []}
                if seeds:
                    left = list(citations_of)
            out.append(
                made
                | (
                    {
                        "not_followed": left,
                        "why": "no DOI, or no source of this review follows citations",
                    }
                    if left
                    else {}
                )
            )
        return Result({"searches": out})

    async def registered(given: SelectedPaper) -> dict[str, Any]:
        """A project document put in the corpus as the paper it is, its text pinned."""
        scoped_run = await look(lambda r: r.run_id)
        if scoped_run is None:
            raise Refused("no Run is open: the researcher starts one with its documents")
        document_id = given.document_id
        content = await context_engine.document_text(
            context.app_state, context.workspace_id, document_id
        )
        copied = (given.title, given.abstract, given.doi, given.reported_type)
        if not given.title or not all(quoted(field, content) for field in copied if field):
            raise Refused(f"copy the title and other details of {document_id} word for word")
        paper = FoundPaper(
            id=make_paper_id(given.doi, "", given.title, metadata=document_id),
            title=given.title, abstract=given.abstract, doi=given.doi,
            pub_type=given.reported_type, providers=["project_documents"],
            source_records=[{"provider": "project_documents", "source_id": document_id}],
        )  # fmt: skip

        def work(record, _data):
            protocol = studies.protocol(record)
            made = studies.log_search(
                record, queries=[document_id], found=1, records=[paper], errors=[],
                sources=["project_documents"], by=by, trace={
                    "purpose": "selected_document",
                    "searched_at": utc_now_iso(),
                    "protocol_id": protocol.id if protocol else None,
                    "retrieved": [{"provider": "project_documents", "source_id": document_id,
                                   "report_id": paper.id, "type_reported": given.reported_type}],
                },
            )  # fmt: skip
            reading = studies.fetched_texts(record).get(made.papers[0])
            if content.strip() and (reading is None or reading.url != document_id):
                record.append(FullText(paper=made.papers[0], url=document_id, by=by, ahead=True,
                                       text=content.strip(), based_on=[made.id]))  # fmt: skip
            return made

        made, _ = await run(work)
        return {"search_id": made.id, "papers": [_compact(paper, code) | {"id": made.papers[0]}]}

    async def fetched(papers: list[FoundPaper]) -> None:
        """Read the open copies of ``papers`` side by side, every address of each, and keep the
        text or why there is none."""
        kept, scoped_run = await look(lambda r: (studies.fetched_texts(r).keys(), r.run_id))
        wanted = [p for p in papers if p.id not in kept]
        one = getattr(context.app_state, "question_fulltext", None) or fetch_fulltext
        got = await asyncio.gather(
            *(fulltext.read_open(p.open_at, one) for p in wanted), return_exceptions=True
        )
        made: list[Stored] = []
        for paper, answer in zip(wanted, got, strict=True):
            if isinstance(answer, list):  # the first stands; the others are kept to choose from
                made += [FullText(paper=paper.id, url=url, text=text, by=by, ahead=n > 0)
                         for n, (url, text) in reversed([*enumerate(answer)])]  # fmt: skip
            else:
                made.append(UnreadText(paper=paper.id, why=str(answer), by=by))

        def save(record, _data):
            if record.run_id == scoped_run:
                have = {i.id for i in record.items(UnreadText)}
                texts = studies.fetched_texts(record)
                for item in made:
                    if item.paper not in texts and item.id not in have:
                        record.append(item)

        if made:
            await run(save)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Read papers")
    async def question_read_papers(
        ids: list[str] | None = None,
        find: str = "",
        start: int = 0,
        url: str = "",
        status: Literal["not_screened", "included", "excluded", "all"] = "all",
        offset: int = 0,
        limit: int = 20,
    ) -> Result:
        """Without ``ids``: the papers of the review, a page at a time (``offset``, ``limit``), what
        is left to do first, then as the sources ranked them, each with its abstract, what was
        noted of it and whether a source gives an open copy. With ``ids``: the text of each, from
        the open addresses its sources gave, with its length and headings, or why none could be
        read (its abstract can still be noted, with that limit). A PDF is taken; else ``pages``
        lists every page that opened and the longest stands until you choose. See whether it is
        the paper or only a page about it: ``url``, with one id, reads another of its addresses
        in its place. ``find`` lists where the paper speaks of a
        word (a question's own term, a table, the dataset's name); ``start`` and ``next`` read on.
        What a paper found stands in its results, tables and appendices: read them before you say
        it does not report something. Open the ones that could change a direction, and note each
        (question_note_papers); a paper only found owes nothing and is counted as not read."""
        if ids:
            return await opened(ids, find, start, url)

        def work(record):
            found = studies.found(record)
            progress = review_work.progress(record, limit=len(found))
            return found, studies.statuses(record), progress, studies.source_ranks(record)

        found, status_of, progress, ranks = await look(work)
        rows = [r for r in progress["items"] if status in ("all", status_of[r["paper_id"]])]
        rows.sort(key=lambda r: (r["next_action"] in ("reviewed", "excluded"),
                                 not r["selected_document"], r["next_action"] == "read",
                                 ranks[r["paper_id"]]))  # fmt: skip
        begin, size = max(0, offset), max(1, min(limit, 50))
        page = rows[begin : begin + size]
        ready, unread = await look(lambda r: (studies.fetched_texts(r), studies.unread_texts(r)))
        papers = []
        for row in page:
            paper = found[row["paper_id"]]
            papers.append(_read(paper, code, status_of[paper.id]) | {
                "next_action": row["next_action"], "decisions": row["decisions"],
                "card": row["card"], "findings": row["findings"],
                "full_text": "ready" if paper.id in ready
                else unread.get(paper.id, "open" if paper.open_at else "no open copy"),
            })  # fmt: skip
        refs = [
            objects.ref("literature.abstract" if found[r["paper_id"]].abstract
                        else "literature.title", r["paper_id"], None)
            for r in page
        ]  # fmt: skip
        return Result(
            {
                "papers": papers,
                "next": begin + size if begin + size < len(rows) else None,
                "coverage": progress["coverage"],
            },
            refs=refs,
        )

    async def chosen(paper: FoundPaper, url: str) -> None:
        """Put the text at ``url``, an address of the paper, in the place of the one that stands."""
        held, now = await look(lambda r: (
            {t.url: t.text for t in r.items(FullText) if t.paper == paper.id},
            studies.full_texts(r).get(paper.id)))  # fmt: skip
        if url not in held and url not in paper.open_at:
            raise Refused(f"url: one of {list(dict.fromkeys([*held, *paper.open_at]))}")
        if url not in held:
            one = getattr(context.app_state, "question_fulltext", None) or fetch_fulltext
            try:
                url, held[url] = (await fulltext.read_open([url], one))[0]
            except fulltext.Unread as error:
                raise Refused(str(error)) from error
        if now is None or now.url != url:
            await run(lambda r, _d: r.append(FullText(
                paper=paper.id, url=url, text=held[url], by=by,
                version=now.version + 1 if now else 1,
                based_on=[now.id] if now else [])))  # fmt: skip

    async def opened(ids: list[str], find: str, start: int, url: str) -> Result:
        """The full text of each paper, or why there is none."""
        found = await look(studies.found)
        if unknown := [i for i in ids if i not in found]:
            raise Refused(f"no search of this review found {unknown}: name papers by the ids "
                          "question_read_papers lists")  # fmt: skip
        for paper in (found[i] for i in ids):
            local = next((x["source_id"] for x in paper.source_records
                          if x.get("provider") == "project_documents"), None)  # fmt: skip
            if local and paper.id not in await look(studies.fetched_texts):
                text = await context_engine.document_text(
                    context.app_state, context.workspace_id, local
                )
                await run(lambda r, _d, p=paper, u=local, t=text: r.append(
                    FullText(paper=p.id, url=u, text=t, by=by)))  # fmt: skip
        if url and len(ids) > 1:
            raise Refused("url is an address of one paper: name that one id")
        await (chosen(found[ids[0]], url) if url else fetched([found[i] for i in ids]))

        def keep(record, _data):
            """A text fetched ahead counts as read once it is opened."""
            texts, read = studies.fetched_texts(record), studies.full_texts(record)
            for i in ids:
                if i in texts and (i not in read or texts[i].ahead):
                    held = texts[i]
                    record.append(FullText(paper=i, url=held.url, text=held.text, by=by,
                                           based_on=held.based_on))  # fmt: skip
            pages: dict[str, dict[str, FullText]] = {}
            for t in record.items(FullText):
                pages.setdefault(t.paper, {})[t.url] = t
            return studies.full_texts(record), studies.unread_texts(record), pages

        (texts, unread, pages), _ = await run(keep)
        room = READ_CHARS // len(ids)
        out, refs = [], []
        for i in ids:
            kept = texts.get(i)
            if kept is None:
                out.append({"id": i, "unread": unread.get(i, "no open copy"),
                            "abstract": frame(found[i].abstract, code)})  # fmt: skip
                refs.append(objects.ref("literature.full_text_unavailable", i, None))
                continue
            row, *others = [
                {"url": t.url, "total": len(t.text),
                 "headings": [frame(h, code) for h in fulltext.headings(t.text)]}
                for t in (kept, *(t for t in pages[i].values() if t.url != kept.url))
            ]  # fmt: skip
            row = {"id": i, **row, **({
                "pages": others,
                "stands": "you chose this one" if kept.based_on
                else "the longest page that opened, until you choose another with url",
            } if others else {})}  # fmt: skip
            if find.strip():
                spots = fulltext.places(kept.text, find)
                row["places"] = [{**p, "text": frame(str(p["text"]), code)}
                                 for p in spots[:PLACES]]  # fmt: skip
                row["more_places"] = max(0, len(spots) - PLACES)
            else:
                begin = max(0, min(start, len(kept.text)))
                part = kept.text[begin : begin + room]
                rest = begin + len(part)
                row |= {"text": frame(part, code), "next": rest if rest < len(kept.text) else None}
            out.append(row)
            refs.append(objects.ref("literature.full_text_excerpt", i, kept.version))
        return Result({"papers": out}, refs=refs)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Note the papers read")
    async def question_note_papers(notes: list[paper_note.PaperNote]) -> Result:
        """Say what the review keeps of the papers you read, several at once: kept or set aside and
        why, and for a kept one each result that bears on an open question or on what the data
        showed, with its passage copied word for word. Look first for numbers on a question's own
        quantity, and for what the paper says its sample could not tell apart. Papers that disagree
        with the data or with each other are worth the most: keep them. Code writes the screening,
        the card, the findings and the appraisal, and checks each passage against the text; what
        does not hold is left out and said (``not_saved``), the rest is kept."""
        if not notes:
            raise Refused("give at least one note")

        def one(note: paper_note.PaperNote):
            return note.paper_id, lambda r, _d: paper_note.note_paper(r, note, by=by)

        made, missed, refs = await each([one(n) for n in notes])
        return Result({"notes": made, **({"not_saved": missed} if missed else {})}, refs=refs)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Put the evidence together",
    )
    async def question_synthesize(
        gaps: list[NewGap] | None = None,
        comparisons: list[evidence_comparison.ComparisonInput] | None = None,
        same_study: list[SameStudy] | None = None,
        no_gap_because: str = "",
        not_found: list[NotFound] | None = None,
        criteria: Criteria | None = None,
    ) -> Result:
        """Record what the papers add up to, any of: ``gaps`` (what the closest study leaves open
        that this one adds; "nobody did it on these very rows" is true of every study and adds
        nothing),
        ``comparisons`` of findings from independent studies, papers that report the
        ``same_study``, why the evidence supports no gap (``no_gap_because``: this study repeats
        or applies what is known, which is worth saying plainly; missing sources, unread texts),
        what you looked for and did ``not_found``, and the review's
        ``criteria`` when you want them written whole: a note adds the line it needs. A line
        reworded or dropped leaves the decisions made on it standing and names them
        (``reworded``): note again those the new words change."""

        def gap(record, given: NewGap):
            made = Gap(
                kind=given.kind, text=given.text, scope=given.scope.strip(), proposed_by=by,
                based_on=list(given.sources), justification=given.justification,
                corpus=studies.corpus_basis(record) if given.justification else [],
                replaces=given.replaces,
            )  # fmt: skip
            if problems := synthesis.gap_issues(record, made):
                raise ValueError("; ".join(problems))
            return {"gap": record.append(made).id, "text": given.text}

        def compared(record, given):
            made = evidence_comparison.record_comparison(record, given, by=by)
            return {"comparison": made.id, "findings": made.findings}

        def grouped(record, given: SameStudy):
            made = synthesis.group_reports(record, reports=given.reports, reason=given.reason,
                                           by=by)  # fmt: skip
            return {"study": made.id, "reports": made.reports}

        def written(record):
            old = studies.protocol(record)
            made = studies.write_protocol(
                record, include=criteria.include, exclude=criteria.exclude, by=by,
                queries=old.queries if old else [], reason=criteria.reason,
                kind=criteria.review_kind, kind_why=criteria.reason,
                stopping_rule=criteria.stopping_rule, staged=old.staged if old else True,
            )  # fmt: skip
            return {"criteria": screening.criteria(made), "version": made.version,
                    "reworded": screening.reworded(record)}  # fmt: skip

        items = [
            *([("criteria", lambda r, _d: written(r))] if criteria else []),
            *((f"same study {g.reports}", lambda r, _d, g=g: grouped(r, g))
              for g in same_study or []),
            *((f"comparison {c.focus!r}", lambda r, _d, c=c: compared(r, c))
              for c in comparisons or []),
            *((f"gap {g.text!r}", lambda r, _d, g=g: gap(r, g)) for g in gaps or []),
            *([("no_gap_because", lambda r, _d: {
                "scope": studies.scope_note(r, reason=no_gap_because, by=by).id})]
              if no_gap_because.strip() else []),
            *((f"not found {n.need}", lambda r, _d, n=n: {"not_found": studies.not_found(
                r, need=n.need, searched=n.searched, by=by).subject}) for n in not_found or []),
        ]  # fmt: skip
        if not items:
            raise Refused("give a gap, a comparison, reports of one study, no_gap_because, "
                          "not_found or the criteria")  # fmt: skip
        made, missed, refs = await each(items)
        return Result({"recorded": made, **({"not_saved": missed} if missed else {})}, refs=refs)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Propose a question")
    async def question_propose(
        text: str = "",
        kind: str = "",
        family: Family | None = None,
        why_it_matters: str = "",
        targets: list[ColumnRole] | None = None,
        unit: str = "",
        population: str = "",
        done_when: str = "",
        refs: list[str] | None = None,
        threats: list[str] | None = None,
        rivals: list[str] | None = None,
        graph: list[Edge] | None = None,
        assigned: str = "",
        drawn: Drawn = "",
        replaces: str = "",
    ) -> Result:
        """Open a question, or give one its next version (``replaces``: what you leave out is
        kept). One for each different thing that could be learnt; a surprising direction costs
        nothing until it is tested. ``refs``: the ids that opened it (items of the data handoff,
        your runs, cards, findings, ``column:<name>``, documents). ``family`` is what code reads:
        which of two models or methods predicts better is a predict question, never a compare of
        groups. ``done_when``: what answer settles it. ``why_it_matters`` is printed in the paper:
        say who is served and how, never "you".
        When the source says the exposure was given at random, "does it raise or lower" is an
        effect question: ask it as they did, with ``assigned`` the passage the data dictionary
        quotes for how that column was given, and in ``drawn`` how you read that passage: by lot
        for each unit is "at random"; chosen, sorted or matched by someone is "not at random".
        Whether the draw was carried out as told is no other reading: the platform says it beside
        the answer. It is a threat to list when something in the data or the source speaks
        against the draw.
        When the groups differ in what else drives the outcome, ask for the difference between
        comparable units and name what is held equal (covariates): that no row can prove a cause
        limits what the answer means, and is no reason to ask for less.
        ``threats``: what else could explain the answer (confounding, selection, reverse
        direction, measurement); ``rivals``: the other explanations; ``graph``: the arrows of an
        effect question, acyclic, each with the kept card that backs it or none.
        Code sets the ceiling of the claim and says why. The researcher picks the main question."""
        words = {
            "text": text, "kind": kind, "family": family, "why_it_matters": why_it_matters,
            "unit": unit, "population": population, "targets": _roles(targets),
            "done_when": done_when, "assigned": assigned.strip(),
            **({"drawn": drawn == "at random"} if drawn else {}),
        }  # fmt: skip
        named = {k: v for k, v in (("threats", threats), ("rivals", rivals)) if v is not None}

        def work(record, data):
            if replaces and not any(words.values()) and "drawn" not in words and not refs:
                made = proposals.find(record, replaces)
            elif not replaces and not (text.strip() and family):
                raise ValueError("a new question gives its text and family; to change one, name "
                                 "it in replaces")  # fmt: skip
            else:
                made = proposals.new_question(
                    record, data, source="agent", proposed_by=by, refs=list(refs or []),
                    replaces=replaces, **{**words, "kind": kind or (family or "")},
                )  # fmt: skip
            if named:
                made = proposals.revise_question(record, data, made.id, **named)
            drawn = framing.draw(record, made, graph, by=by) if graph else None
            return made, drawn

        (made, drawn), rows = await run(work)
        await survey.question_opened(context)
        return Result(
            {
                "question": made.id, "text": made.text, "refs": made.refs,
                "ceiling": made.ceiling, "why_not_higher": made.ceiling_reasons,
                "threats": made.threats, "rivals": made.rivals,
                **({"graph": drawn.id, "unsourced": framing.unsourced(drawn)} if drawn else {}),
                **({"next": "earlier studies are being read for this now. Go on with your other "
                    "questions; before you ask the researcher which to take, call question_survey "
                    "with the id of the one you would recommend: what it finds may change the "
                    "choice"} if survey.under_way(context) else {}),
            },
            refs=rows,
        )  # fmt: skip

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Draft hypotheses to explore",
    )
    async def question_propose_hypothesis_candidates(
        candidates: list[hypothesis_candidates.CandidateInput], question_id: str = ""
    ) -> Result:
        """Draft ideas of what the answer could be, wide, from what you ran and what the survey
        found: what drives it, for whom or when it differs, what else could look the same, what
        another field would say. A line each is enough: make them differ in the mechanism. Draft
        again when something new turns up. A draft may rest on nothing yet or on whatever
        this study has opened (``refs``: ids of the data handoff, your runs, cards, findings,
        ``column:<name>``, documents);
        ``revises`` names the draft this is a new version of. The result names what the data
        handoff holds on its columns that it does not cite. ``question_id``: left out, the main
        question, or none yet."""
        if not candidates:
            raise Refused("give at least one draft")

        def one(candidate: hypothesis_candidates.CandidateInput):
            def work(record, data):
                try:
                    meant = proposals.question_meant(record, question_id).id
                except ValueError:
                    if question_id:
                        raise
                    meant = ""  # an idea may come before its question
                item = hypothesis_candidates.propose(record, data, meant, candidate, by=by)
                return {"id": item.id, "question": item.question, "statement": item.statement,
                        "look": item.look,  # what the data stage computed on its columns, not cited
                        "package_on_its_columns": data_view.on_columns(
                            record, item.columns, item.refs)}  # fmt: skip

            return candidate.statement[:80], work

        made, missed, refs = await each([one(c) for c in candidates])
        return Result({"assurance": "exploratory", "candidates": made,
                       **({"not_saved": missed} if missed else {})}, refs=refs)  # fmt: skip

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Propose a hypothesis")
    async def question_propose_hypothesis(
        form: str = "",
        statement: str = "",
        mechanism: str = "",
        prediction: Prediction | Literal[""] = "",
        refuted_if: str = "",
        test: TestPlan | None = None,
        sesoi: Sesoi | None = None,
        columns: list[ColumnRole] | None = None,
        grounds: list[str] | None = None,
        theory: str = "",
        theory_grounds: list[str] | None = None,
        secondary: list[str] | None = None,
        reasoning: list[str] | None = None,
        rival: bool | None = None,
        rival_prediction: str = "",
        candidate_id: str = "",
        replaces: str = "",
        question_id: str = "",
    ) -> Result:
        """State a hypothesis on the main question, grow one from a draft (``candidate_id``), or
        give one its next version (``replaces``). What you leave out is taken from the version or
        the draft, the columns from the question; what a draft cannot give is carried as a limit.

        ``form``: effect (a factor changes the outcome), performance (a model predicts at least
        this well), structure (the data holds these groups or this shape), equivalence (two things
        differ by less than what matters), or your own word for another (a mediation).
        ``prediction``: which way the pair of columns of an
        effect, associate or compare question goes; "≈ 0" is inside the size that matters on both
        sides, "< size" and "> -size" short of it on one side ("it brings in less than it costs").
        ``refuted_if``: the result that would show it wrong, in your words. Left out with a
        prediction, code writes it for the plain association of the pair ("wrong if it is zero or
        below"): say it yourself for any other claim (a gap that grows, a path through something).
        ``grounds``: kept cards, or items of the data handoff and your runs; a theory rests on
        kept cards (``theory_grounds``). What earlier studies found of the size and the causes
        belongs in it: the mechanism they saw, what they held equal, and, with their size put in
        this outcome's own unit, where this one expects otherwise and why. A size far from theirs
        is a rival to state, not a success. It says something the study could learn, not a number
        your analysis
        already gave: where the difference grows or goes, through what, or that it is too small to
        matter (equivalence), as useful to the decision as a winner.
        ``sesoi``: the size that would change the decision, never the effect seen; the size agreed
        with the question is taken when you leave it out.
        ``rival``: another explanation, true or not beside the leading one, with
        ``rival_prediction``: what would come out differently if its mechanism is at work (only in
        some periods or groups, gone once something is held, another quantity moves).
        ``secondary``: what else it predicts that nobody looked at. ``reasoning``: the steps from
        the theory to the prediction."""
        optional = {
            k: v
            for k, v in (("prediction", prediction), ("refuted_if", refuted_if),
                         ("sesoi", sesoi), ("test", test))
            if v
        }  # fmt: skip
        chain = {"theory": theory, "theory_grounds": list(theory_grounds or []),
                 "mechanism": mechanism, "secondary": list(secondary or [])}  # fmt: skip
        near: dict[str, str] = {}
        ideas: list[dict[str, str]] = []
        left: list[str] = []
        reading: list[str] = []

        def work(record, data):
            question = proposals.question_meant(record, question_id, replaces, candidate_id)
            made = proposals.new_hypothesis(
                record,
                data,
                question_id=question.id,
                form=form,
                reasoning=list(reasoning or []),
                statement=statement,
                chain=chain,
                rival=rival,
                rival_prediction=rival_prediction,
                columns=_roles(columns),
                grounds=list(grounds or []),
                proposed_by=by,
                candidate=candidate_id or None,
                replaces=replaces or None,
                **optional,
            )
            # what the data stage computed on its columns that it does not rest on
            near.update(data_view.on_columns(record, made.columns, made.grounds))
            ideas.extend(
                {k: c[k] for k in ("id", "statement", "distinguishes")}
                for c in hypothesis_candidates.ungrown(record, question.id)
            )
            reading.extend(rules.against_pilot(made, data_view.amounts(record)))
            held = [h.columns for h in phases.current_hypotheses(record)
                    if h.question == made.question]  # fmt: skip
            left.extend(rules.unexpected(question.targets, held))
            return made

        made, refs = await run(work)
        return Result(
            {
                "hypothesis": made.id,
                "question": made.question,
                "look": made.look,
                "looked": made.looked,
                "refuted_if": made.refuted_if,
                "limits": made.limits,
                "reading": reading,
                "package_on_its_columns": near,
                # the study's other explanations, shown while they can still become rivals
                **({"ideas_not_taken_up": ideas} if ideas else {}),
                # what the question asks about and no hypothesis covers: each may take its own
                **({"asked_and_not_expected": left} if left else {}),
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
        """Have a reviewer on another model challenge the open questions and what is drafted of
        their answers, while they are easy to change: a stronger lead nobody took up, a question
        these rows cannot answer, a direction or an explanation nobody opened. It
        takes a few minutes and changes nothing. Revise or take back what a point shows wrong, and
        say so with answer_review; the points stand on the card where the researcher chooses, and
        the review of the finished work goes on from them. Nothing waits for an answer now."""
        from management.core.errors import APIError
        from management.workspace import review as reviews
        from management.workspace.question import critic

        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
        try:
            made = await critic.challenge(context.app_state, workspace, context.user_id)
        except APIError as error:
            raise Refused(str(error)) from error
        async with study_reads(context.app_state, context.workspace_id) as db:
            report = await reviews.review_report(db, workspace)
        return Result(
            {
                "challenge": made["id"],
                "state": made["state"],
                "reason": made.get("reason", ""),
                "report": report,
            }
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Take back a question or a hypothesis",
    )
    async def question_withdraw(item_id: str, reason: str) -> Result:
        """Take back one of your open questions or hypotheses: a duplicate, or a direction the data
        or a paper closed. ``reason``: what closed it; the handoff carries it. To change one you
        still hold, propose its next version (``replaces``)."""

        def work(record, _data):
            if any(h.id == item_id for h in proposals.hypotheses(record)):
                return proposals.withdraw_hypothesis(record, item_id, reason, by)
            return proposals.withdraw_question(record, item_id, reason, by)

        made, refs = await run(work)
        return Result({"withdrawn": item_id, "decision": made.id}, refs=refs)

    def _subject(stop: str, subject: str) -> str:
        """What a decision at ``stop`` is about: the subject named, or, for a stop on the study
        as a whole (goal, sensitive, domain), the stop itself."""
        return subject.strip() or stop

    async def _decided(asked: Asked, made: Answered) -> None:
        """An answer at a stop is a decision of the question core. The researcher's own words
        (Other) wait for the agent to read them (``question_settle``): code does not guess what
        they mean. A question asked back or put off decides nothing yet."""
        if made.response == "answer":
            made.data |= {"next": RECORD_ANSWER}
            return
        if made.response not in ("method", "choose"):
            return
        chosen = next((o for o in asked.options if o.label.strip() == made.text.strip()), None)
        stop, measured = asked.extra["stop"], getattr(chosen, "measured", None)
        amount = getattr(chosen, "size", None) if stop == phases.SESOI else None
        if stop == TIMING and measured is None:
            made.data |= {"next": RECORD_ANSWER}
            return
        if stop == TIMING or amount is not None:
            columns = data_view.timing_columns(asked.extra["subject"])
            outcome = stop == phases.SESOI and await look(lambda r: proposals.outcome_of(
                r, asked.extra["subject"], data_view.read(r, None, r.facts).columns))  # fmt: skip
            about = (dict.fromkeys(columns, _value(measured)) if stop == TIMING
                     else {outcome or STUDY: _amount(amount)})  # fmt: skip
            # an option they chose is their answer; a method is the assistant's own
            who = Actor("user", context_of_tool.user_id) if made.response == "choose" else actor
            async with study_writes(context.app_state, context.workspace_id) as db:
                await state_all(db, about, "timing" if stop == TIMING else "size_that_matters", who,
                                because=f"{asked.question} {made.text}")  # fmt: skip
            made.data |= {"answer": made.text, "known": made.response == "choose"}
            return
        decision = Decision(
            reads_as=getattr(chosen, "reads_as", None),
            stop=asked.extra["stop"],
            subject=_subject(asked.extra["stop"], asked.extra["subject"]),
            choice=made.text,
            reason=asked.question,
            # a method is the assistant's own: nobody confirmed it
            known=made.response == "choose",
            by=by if made.response == "method" else str(context_of_tool.user_id),
        )
        saved, refs = await run(lambda r, _d: r.append(decision))
        made.data |= {"answer": saved.choice, "known": saved.known, "decision": saved.id}
        made.refs = refs

    plan = AskPlan(after=_decided, check=ANSWER_CHECK)

    async def handoff_preview(summary: str | None = None) -> Result:
        from management.core.errors import APIError
        from management.workspace.question.routes import publish_handoff

        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            current = await runs.open_run(db, workspace.id)
            if current is None:
                raise Refused("no Run is open: the researcher starts one to hand the study on")
            record = await store.load(db, workspace)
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
            "known": data_view.stated(known_of(record)),
            "earlier_studies": studies.known_said(record),
            "data_handoff": draft.data_handoff.model_dump() if draft.data_handoff else None,
        }
        return Result(data, words=_strings(data))

    async def preview_handoff_card(summary: str) -> Result:
        proposed = await handoff_preview(summary)
        question = proposed.data["question"] or {}
        limits = [x for x in proposed.data["limitations"] if not phases.PLAN.is_own(x)]
        # what the card shows beside the assistant's summary; the package is there to open
        brief = {
            "if_you_agree": "The next step plans how to check what is expected below.",
            "if_you_do_not": "Nothing is handed on; say what to change.",
            "question": question.get("text"),
            "expects": [
                {"statement": h["statement"], "wrong_if": h["refuted_if"],
                 "size": {k: h["sesoi"][k] for k in ("value", "metric")} if h["sesoi"] else None}
                for h in proposed.data["hypotheses"]
            ],
            **({"what_is_known": known} if (known := proposed.data["earlier_studies"]) else {}),
            # columns of the question they chose that the study leaves out from here on
            "left_out": rules.unexpected(
                question.get("targets") or {}, [h["columns"] for h in proposed.data["hypotheses"]]
            ),
            "limitations": _first(limits),
            # what the assistant read in their words, beside those words
            "as_read": proposed.data["known"],
        }  # fmt: skip
        return dataclasses.replace(proposed, data={"brief": brief, **proposed.data})

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["published"],
        title="Hand off the study to Design",
        preview=preview_handoff_card,
    )
    async def question_request_handoff(summary: str) -> Result:
        """Ask the researcher to hand the study on: the main question with its hypotheses. What this
        data leaves in doubt goes on with it as a limitation, with how far it could move the
        result. The card is the
        preview, with every limit code found; the package is refused, with why, when a claim rests
        on a quote code did not find or a column known only after the outcome is used as a cause or
        predictor. ``summary``: only what is new since they chose the question, in their words and
        without terms of statistics: what you expect to see, what result would show it wrong,
        and the doubt that matters most; when the study changed after its review, what
        changed. Once it is published, end the turn with a short summary."""
        from management.core.errors import APIError
        from management.workspace.question.routes import publish_handoff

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
            record = await store.load(db, workspace)
            if record.question_intake:
                await intake.check_documents(db, workspace.project_id, record.question_intake)
            current = await runs.open_run(db, context.workspace_id)
            if (
                current is None
                or current.id != run.id
                or approved.get("basis") != store.handoff_basis(record, run.id)
            ):
                raise Refused("the study changed: call question_request_handoff again")
            try:
                made = publish_handoff(record, readiness, by=str(context.user_id),
                                       restatement=summary, run_id=str(run.id))  # fmt: skip
                if made.document_sha256 != approved.get("document_sha256"):
                    raise Refused("the document changed: call question_request_handoff again")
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

    def not_a_stop(arguments) -> str | None:
        """What the answer could not be kept with, said before the card is shown: a refusal after
        the researcher answered would lose their answer and ask them again."""
        stop = str(arguments.get("stop"))
        if stop not in STOPS:
            return (
                f"stop is one of {sorted(STOPS)}; the main question, a change of what was chosen "
                "and the handoff have cards of their own (question_request_choose, "
                "question_request_change, question_request_handoff)"
            )
        if stop in NAMED and not str(arguments.get("subject") or "").strip():
            return f"a question at {stop} names its subject (the item or the column)"
        given = arguments.get("options") or []
        if stop in YES_NO and any(o.get("reads_as") is None for o in given):
            return f"at {stop}, give each option its reads_as: yes, no or open"
        return None

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        asks=ask_flow.asks_for(context.app_state, context.workspace_id, plan),
        waits=ask_flow.waits,
        refuses=not_a_stop,
        title="Ask you",
    )
    async def ask_researcher(
        stop: str,
        subject: str,
        question: str,
        kind: Literal["method", "fact", "value"],
        context: Context,
        options: list[Reply] | None = None,
        scope: list[str] | None = None,
        blocks: list[str] | None = None,
        detail: str | None = None,
        follows_check: str | None = None,
        picture: Picture | None = None,
        pick: Pick = "one",
        settles: str | None = None,
    ) -> Result:
        """Ask the researcher what only they can say and the answer turns on. Worth asking: which
        decision the answer serves and the smallest difference that would change it, how the groups
        came about, values that look wrong, and whether a column is known when the prediction is
        made. What the brief, a document or the columns make plain is settled without them
        (question_settle); what they leave open goes on as your reading.
        ``stop``: goal, domain, sensitive (personal data or a vulnerable group), ethics (one
        checklist item as ``subject``), attribute (a column nobody can change), timing, values,
        row_order, or sesoi (once for the study, and before you show any estimate: what acting on
        the answer costs them, never the effect the data show). ``subject``: the column, item,
        question or hypothesis it is about. At sensitive, attribute and row_order each option has
        its ``reads_as``; at sesoi its ``size``.
        ``kind``: fact or value waits for them; method is yours to choose, does not wait and they
        may change it. ``blocks``: the tools that wait if it is put off. ``follows_check``: the
        check that found their earlier answer at odds with the sources, when you ask again showing
        its evidence. ``settles``: the old words of a question they put off."""
        subject = _subject(stop, subject)
        asked = Asked(
            question, kind, context, options or [], list(scope or []), list(blocks or []),
            detail, follows_check, settles, picture, pick, extra={"stop": stop, "subject": subject},
        )  # fmt: skip
        made = await ask_flow.ask(context_of_tool, plan, asked)
        return Result(made.data, refs=made.refs)

    context_of_tool = context
    ask_researcher.fn.__doc__ = f"{cleandoc(ask_researcher.fn.__doc__ or '')}{EASY}"
    return [
        ask_researcher,
        question_settle,
        question_write_purpose,
        question_read_data,
        question_run_code,
        *survey.toolkit(context),
        question_search_literature,
        question_approve_sources,
        question_read_papers,
        question_note_papers,
        question_synthesize,
        question_propose,
        question_propose_hypothesis_candidates,
        question_propose_hypothesis,
        question_withdraw,
        question_request_challenge,
        question_request_choose,
        question_request_change,
        question_request_handoff,
        *expectations.toolkit(context),
        *report.tools("question", overview, context, question_results.SECTIONS),
    ]
