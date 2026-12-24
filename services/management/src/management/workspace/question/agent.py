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
from collections import Counter
from contextlib import contextmanager
from inspect import cleandoc
from typing import Any, Literal

from logos_agent import Option, Refused, Result, ToolSpec, tool
from logos_agent.framing import frame, nonce_for
from logos_agent.questions import EASY, Context, Pick, Picture
from logos_data.objects import Run, Stored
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
    rules,
    synthesis,
)
from logos_question import challenge as challenge_core
from logos_question.data_view import ATTRIBUTE, KNOWN_AFTER, KNOWN_BEFORE, ROW_ORDER, TIMING, VALUES
from logos_question.families import Family
from logos_question.handoff import REQUEST_BACK
from logos_question.literature import fulltext, screening, trace
from logos_question.literature import note as paper_note
from logos_question.literature import work as review_work
from logos_question.literature.models import make_paper_id, normalise_doi, utc_now_iso
from logos_question.literature.note import PaperAppraisal, PaperFinding
from logos_question.objects import (
    Bearing,
    Decision,
    FoundPaper,
    FullText,
    Gap,
    GapJustification,
    GapKind,
    Prediction,
    ProposedSources,
    Question,
    ScreeningRound,
    SearchRun,
    Sesoi,
    Stance,
)
from pydantic import BaseModel

from management.workspace import answer_check, intake, objects, report, runs
from management.workspace import ask as ask_flow
from management.workspace import context as context_engine
from management.workspace.ask import Answered, Asked, AskPlan
from management.workspace.models import Workspace
from management.workspace.phases import PhaseAccess
from management.workspace.question import expectations, store
from management.workspace.question import results as question_results
from management.workspace.question.literature import literature_of
from management.workspace.readable import short_levels
from management.workspace.record import Actor, RecordMoved, study_reads, study_writes
from management.workspace.run_scope import requested_run, studio_read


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
        TIMING,
        VALUES,
    }
)


#: Where the question agent looks before it asks what it could find itself.
#: The stops whose decision is about one named item (a checklist item, a column, a hypothesis),
#: never the study as a whole.
NAMED = frozenset({phases.ETHICS, ATTRIBUTE, phases.SESOI, TIMING, VALUES})
#: The stops the agent settles itself, under its own name: they ask for
#: research training, not for something only the researcher knows. They read them at the handoff.
ASSISTANTS = frozenset({phases.GAP, phases.THEORY, phases.RIVALS})
#: What the agent does with the researcher's own words at a stop.
RECORD_ANSWER = (
    "the researcher answered in their own words: record it with question_record_answer, known "
    "false when they say they do not know: then decide it yourself on the evidence (decide, "
    "because)"
)
SOURCES = (
    "the selected Project Documents and academic literature; a literature-only Run starts here",
    "when a data handoff is pinned, it is the first evidence of a data question: "
    "question_read_data gives all of it at once (package), each item with its id and numbers; "
    "read it whole before you open questions, and read_input for an item in full. A lead the data "
    "stage computed but did not write up as a pattern is still a lead. When a meaning or time "
    "window for a named variable is missing, record that precise data need with "
    "question_record_data_need.",
    "question_search_literature, question_lookup_papers, question_read_papers and "
    "question_read_fulltext, and your source cards: what the studies say, quoted",
    "this Workspace's record: the purpose, the decisions at the stops, the questions",
)


#: How much of the data handoff question_read_data sends whole (characters of JSON, about 15k
#: tokens). A larger package goes as a map of its parts, and read_input gives each part in full.
PACKAGE_CHARS = 60_000
#: How many items of one part the map keeps by name.
PACKAGE_ITEMS = 40


def _brief(item: Any) -> Any:
    """An item of the package by what names it: its id, kind, columns and a short description."""
    if not isinstance(item, dict):
        text = str(item)
        return text if len(text) <= 200 else f"{text[:200]}…"
    kept = {k: item[k] for k in ("id", "kind", "check", "columns", "status", "part") if k in item}
    for k in ("description", "text", "rule", "command"):
        if isinstance(item.get(k), str):
            kept[k] = item[k] if len(item[k]) <= 200 else f"{item[k][:200]}…"
            break
    return kept


def _part(items: list[Any]) -> dict[str, Any]:
    """One part of the package: how many items, the first ones by name, how many were left out."""
    part: dict[str, Any] = {
        "count": len(items),
        "items": [_brief(i) for i in items[:PACKAGE_ITEMS]],
    }
    if len(items) > PACKAGE_ITEMS:
        part["left_out"] = len(items) - PACKAGE_ITEMS
    return part


def fit_package(package: dict[str, Any]) -> dict[str, Any]:
    """The package whole when it fits the model; otherwise each part by its items' ids, columns
    and counts, with how many were left out, so the agent reads the parts it needs in full."""
    if len(json.dumps(package, default=str)) <= PACKAGE_CHARS:
        return package
    fitted: dict[str, Any] = {
        "whole": False,
        "how_to_read": (
            "The data handoff is too large to send at once. Each part below names its items; "
            "read_input with the data handoff's input ref and a topic (dictionary, findings, "
            "patterns, analyses, constraints, transformations) gives them in full."
        ),
    }
    for key, value in package.items():
        if key == "findings_by_kind" and isinstance(value, dict):
            fitted[key] = {kind: _part(items) for kind, items in value.items()}
        elif key == "mined" and isinstance(value, dict):
            fitted[key] = _part(
                [f"{name}: {str(found)[:160]}" for name, found in sorted(value.items())]
            )
        elif isinstance(value, list):
            fitted[key] = _part(value)
        else:
            fitted[key] = value
    return fitted


def fit_leads(leads: Any) -> Any:
    """The leads whole when they fit; otherwise how many, and the first ones by id and text."""
    if len(json.dumps(leads, default=str)) <= PACKAGE_CHARS // 2:
        return leads
    items = leads.items() if isinstance(leads, dict) else enumerate(leads)
    return _part([f"{name}: {str(text)[:160]}" for name, text in items])


#: How many papers a search shows at once; the rest are read page by page (question_read_papers).
SHOWN = 30
#: How many characters of a full text one read gives; the rest is read from ``next``.
READ_CHARS = 30_000
#: How many places of a word in a full text one read shows.
PLACES = 25
#: How long one run of the agent's code on the exploration rows may take.


def _first(texts: list[Any]) -> dict[str, Any]:
    """What a card says of a long list: how many, and the first three in words."""
    return {"count": len(texts), "first": [str(x) for x in texts[:3]]}


async def _pdf_text(data: bytes) -> str:
    """A fetched PDF's text, read as the project's documents are (``context.pages_of``)."""
    pages = await asyncio.to_thread(context_engine.pages_of, "pdf", "paper.pdf", data)
    return "\n".join(p.text for p in pages)


#: how many open copies are fetched beside a page of abstracts
FETCHED_AHEAD = 12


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


class ChallengeAnswer(BaseModel):
    """The answer to one point of the latest challenge."""

    index: int
    verdict: Literal["accepted", "rejected"]
    reason: str
    evidence: list[str]


def _json(text: str, what: str) -> Any:
    try:
        return json.loads(text or "{}")
    except json.JSONDecodeError as error:
        raise Refused(f"{what} is not JSON: {error.msg}") from error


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
        ref = str(item.get("ref") or "") if isinstance(item, dict) else ""
        quote = answer_check.plain(item.get("quote") or "") if isinstance(item, dict) else ""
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
            result = await read(
                ref, topic=item.get("topic"), query=item.get("query"), cursor=item.get("cursor", 0)
            )
            if not result.refs or result.refs[0].get("kind") != "data.handoff":
                raise Refused("cite a project document or the pinned data publication")
            # what the critic was shown, and the publication itself (``topic="publication"``)
            pages = [result.data, (await read(ref, topic="publication", query=None, cursor=0)).data]
            # a quote with no topic is looked for in the whole publication, page after page
            for topic in [] if item.get("topic") else list(result.data.get("topics") or {}):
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


class ColumnTiming(BaseModel):
    """Whether a column is known before the outcome (``question_settle_timing``), with the passage
    that says so: of a project document or the data handoff, or the researcher's answer."""

    column: str
    known_before: bool
    reason: str
    ref: str
    quote: str = ""


class Weighed(BaseModel):
    """Another open question the proposed one is set beside (``question_request_choose``): what it
    would teach and why it is not the main one; it goes on with the handoff."""

    question_id: str
    why_not: str


class SizeThatMatters(Sesoi):
    """The smallest difference that would change the researcher's decision, put on the card of the
    question's choice. ``stated_by_researcher``: they gave it (their brief, a document, an
    answer); False: your suggestion, from the literature or what is at stake, never from the effect
    these data show."""

    stated_by_researcher: bool


class LeadNote(BaseModel):
    """Why a lead of the data handoff is not pursued (``question_note_leads``)."""

    lead: str
    why: str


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
        weighed: list[Weighed] | None = None,
        size: SizeThatMatters | None = None,
    ) -> Result:
        def build(record):
            options = proposals.questions(record)
            selected = proposals.find(record, question_id)
            current = next((q for q in options if q.main and q.chosen_by), None)
            why_not = {w.question_id: w.why_not for w in weighed or []}
            purpose = framing.purpose(record)
            # the kept studies each question takes in, and those none takes in, beside the choice
            papers, untaken = synthesis.papers_of_questions(record, options)
            # what the reviewer of the open questions found on each, and its score
            challenged = challenge_core.latest(record, "questions")

            def reviewed(q):
                if challenged is None or q.id not in challenged.on:
                    return None
                return {
                    "points": [p.model_dump() for p in challenged.points if p.on == q.id],
                    "score": next((s.model_dump() for s in challenged.scores if s.on == q.id),
                                  None),
                }  # fmt: skip

            return {
                # what the card shows; the rest is there for who opens it
                "brief": {
                    "question": selected.text,
                    "why_it_matters": selected.why_it_matters,
                    "reason": reason,
                    "weighed": [
                        {"question": q.text, "why_not": why_not.get(q.id, "")}
                        for q in options
                        if q != selected
                    ],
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
        """Ask the researcher to choose the main question among the open ones, once the data
        handoff, your own analyses and the papers stand side by side. ``reason``: what this
        question would teach given all three, the gap it fills and what it leaves open; its fit
        to the stated purpose is one reason among others, not the test the others fail.
        ``weighed``: each other open question, with what it would teach and why it is not the
        main one; they stay directions of the study and go on with the handoff. The card shows
        the kept studies each question takes in and those none takes in. The researcher can
        decline and choose a different one. They read ``reason`` and each ``why_not`` on it and
        may never have studied research: say what each question would tell them about what they
        want to decide, without column names or terms of statistics.
        Recommend the question whose number they would decide on, among those these rows can
        answer; a better study that needs new data is advice for afterwards, said in ``reason``.
        A way of working it out that
        they mentioned ("just compare the averages") is a wish about the method, not the goal:
        when it would mislead the decision, recommend the comparison that serves the goal, show
        the one they asked for beside it, and say in one plain sentence why they differ.
        ``size``: always give it for a question that compares or predicts: the smallest
        difference that would change their decision, so they settle both at once: the one they
        stated, or your suggestion
        with what it would mean for them in ``source``. A suggestion they let stand stays yours.
        The question's hypotheses take this size; do not ask for it again."""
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
            if size is not None:
                stated = size.stated_by_researcher
                proposals.agree_size(
                    record, chosen.id, Sesoi(**size.model_dump(exclude={"stated_by_researcher"})),
                    by=person if stated else by, known=stated,
                )  # fmt: skip
            return chosen

        return await apply_card("question_request_choose", work)

    def correction(text: str, done_when: str, unit: str, population: str, targets_json: str):
        return {
            "text": text.strip(),
            "done_when": done_when.strip(),
            "unit": unit.strip(),
            "population": population.strip(),
            "targets": _json(targets_json, "targets_json") if targets_json else {},
        }

    async def correct_preview(
        question_id: str,
        reason: str,
        text: str = "",
        done_when: str = "",
        unit: str = "",
        population: str = "",
        targets_json: str = "",
    ) -> Result:
        given = correction(text, done_when, unit, population, targets_json)

        def build(record):
            data = data_view.read(record, None, record.facts)
            current, changed = proposals.correction(record, data, question_id, **given)
            columns = (
                {"columns": {r: ", ".join(c) for r, c in changed["targets"].items()}}
                if "targets" in changed else {}
            )  # fmt: skip
            return {
                "brief": {
                    "question": changed.get("text") or current.text,
                    "what_was_wrong": reason,
                    **columns,
                },
                "current": {k: getattr(current, k) for k in changed},
                "proposed": changed,
                "reason": reason,
            }

        return await preview_card(build)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        preview=correct_preview,
        title="Correct the chosen research question",
    )
    async def question_request_correct(
        question_id: str,
        reason: str,
        text: str = "",
        done_when: str = "",
        unit: str = "",
        population: str = "",
        targets_json: str = "",
    ) -> Result:
        """Ask the researcher to approve a correction of the chosen main question: a method named
        for what it is not, a scope wider than the rows can show ("later periods" on one later
        block), columns that belong to the decision and were left out, a completion criterion
        nobody computes. Give only the fields that change, and in ``reason`` what was wrong and
        what shows it. The question stays chosen, and its hypotheses and candidates go on with
        it: give a hypothesis its next version when the correction changes what it says.

        Ask only when the answer would mean something else to the researcher, once for all that
        is wrong, in the words they use. A further check goes to the design, and what the file
        does not hold is a limitation: neither changes the question, so neither is asked here."""
        given = correction(text, done_when, unit, population, targets_json)
        return await apply_card("question_request_correct", lambda r, d, key: proposals.correct(
            r, d, question_id, by=str(context.user_id), reason=reason, approval_key=key, **given,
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
        ground a candidate or a hypothesis. Refused when no handoff is pinned."""
        from logos_data.objects import Look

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
        clean = held.facts.get("clean_version") or version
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
        code: str, columns: list[str], comparisons: int, purpose: str, continues: str = ""
    ) -> Result:
        """Your notebook on the exploration rows of the pinned data version: explore with python
        you write, at any phase, in as many steps as the question needs. Each call is one step.
        ``continues`` (the run_id of an earlier step) goes on from it with its variables, tables
        and fitted models still there, so you only write what is new; leave it empty to start
        afresh.

        Work as a careful analyst would: look at the data before you model it; take further what
        the data handoff left open and look for what it did not (who, when, under what condition,
        through what), so a question can rest on it (its run id in ``refs``); run the comparison
        a question asks, beside the simplest baseline on the same rows; follow up what surprises
        you (a method below the baseline, one fold or period unlike the others, a gain that
        vanishes) until you know whether it is the data or your code. Methods that do no better
        than no skill cannot be told apart: find out why first (a predictor left out, a period
        that shifted), then compare them on a model that predicts. Test what each rival
        explanation predicts; and size what you found: its interval, and how small a difference
        the rows held out could tell from noise. Do it before you draft a hypothesis, so it rests
        on the quantity it predicts.

        ``exploration.parquet`` in the working directory holds ``columns`` (those this step and
        the ones it continues read, no other) and the outcome, after the data stage's approved
        steps, in the rows' order; pandas, scikit-learn, scipy and statsmodels are there, no
        network, five minutes for a step with those before it: a step that runs to the limit is
        lost, so start a resampling or a search small (a hundred draws, a few settings), read
        how long it took, and grow it only when the answer needs it. Keep the design the study would
        use: later rows tested on a model fit on earlier ones when the order matters,
        transformations fit inside the training fold. Leave out a column known only after the
        outcome. Print one JSON object on the last line, every number under its name.

        ``comparisons``: how many contrasts this step computes, for the look ledger (1 when it
        only reads). ``purpose``:
        which question, candidate or challenge point it informs. Each run is a look: a hypothesis
        on these columns is stated after looking, stays exploratory and is confirmed only on the
        rows held out, which no code here reads. The run's id grounds a candidate or hypothesis."""
        from logos_agent.sandbox import feedback
        from logos_data.objects import Look
        from logos_dataset.runs import add_run

        from management.workspace import kinds, notebook, sandbox
        from management.workspace.exposure import OPEN, scope_of
        from management.workspace.record import parse

        if not code.strip() or not (columns or continues):
            raise Refused("give the code and the columns it reads")
        comparisons = max(1, comparisons)  # reading the columns is one look, whatever it computes
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            held = await store.load(db, workspace)
            source, version = held.data_workspace, (held.facts or {}).get("version")
            clean = (held.facts or {}).get("clean_version") or version
            if source is None or not held.pinned or version is None:
                raise Refused("No data handoff is pinned: there are no rows to analyse.")
            # the output answers to the data's own exposure, not to this Workspace's
            min_cell = kinds.kind_of(source.kind).min_cell
            if min_cell is None:
                raise Refused(f"A {source.kind} Workspace has no rows to analyse.")
            with _pinned_data_scope(source.id, held.data_source_run_id):
                policy = sandbox.disclosure(
                    await min_cell(context.app_state, db, source.id),
                    open_=await scope_of(db, source) == OPEN,
                )
        rows = kinds.kind_of(source.kind).rows
        if rows is None:
            raise Refused(f"A {source.kind} Workspace has no rows to analyse.")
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
        tables = {"exploration.parquet": hashlib.sha256(given["table"]).hexdigest()}
        before = next(
            (r for r in held.items(Run) if r.command == whole and r.tables == tables
             and r.execution_status == "succeeded"), None,
        )  # fmt: skip
        if before is not None:
            return Result({"run_id": before.id, "output": before.output,
                           "note": "already ran: this is the result of the same code"})  # fmt: skip
        started = time.monotonic()
        done = await notebook.run_step(sandbox, found, given, earlier, code, policy)

        def keep(record, _data):
            made = add_run(
                record, command=whole, image=sandbox.image(), version_id=version, tables=tables,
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
        title="Settle which columns are known before the outcome",
    )
    async def question_settle_timing(columns: list[ColumnTiming]) -> Result:
        """Settle, for each column on the predicting side of your question whose timing the data
        stage left open (question_read_data lists its answers), whether its value is known before
        the outcome. Read it from the data's documents or dictionary: ``ref`` is the document
        (doc:...) or the pinned input, ``quote`` the passage word for word; a passage that says
        when a group of columns was recorded settles each column of the group. When no source says
        it, do not leave the column out for that: ask the researcher once for the columns
        recorded together (ask_researcher, stop timing, the subject their names separated by
        commas) and give the answer's decision id as ``ref``. When they do not know, the call is
        yours (question_record_answer, known false,
        ``decide`` before or after, ``because``), and this tool is not needed. One known only
        after the outcome cannot predict or cause it: leave it out of the question."""
        if not columns:
            raise Refused("name at least one column")
        answers, quoted_in = [], []
        for item in columns:
            if not item.reason.strip():
                raise Refused(f"{item.column}: say why")
            (answers if item.ref.startswith("decision-") else quoted_in).append(item)
        await _answer_holds(context, actor, [{"ref": i.ref, "quote": i.quote} for i in quoted_in])

        def work(record, data):
            facts = (record.facts or {}).get("known_before", {})
            said = {d.id: d for d in record.items(Decision) if d.stop == TIMING and d.known}
            for item in columns:
                if item.column not in data.columns:
                    raise ValueError(f"{item.column} is not a column of the data version")
                if item.column in facts:
                    raise ValueError(f"the data stage already settled {item.column}")
            unknown = {d.id for d in record.items(Decision) if d.stop == TIMING and not d.known}
            for item in answers:
                if item.ref in unknown:
                    raise ValueError(
                        f"{item.ref} says the researcher does not know: {item.column} is yours to "
                        "decide with question_record_answer (known false, decide before or "
                        "after, because), not a fact a source settles"
                    )
                answer = said.get(item.ref)
                if (
                    answer is None
                    or answer.by == by
                    or item.column not in data_view.timing_columns(answer.subject)
                ):
                    raise ValueError(f"{item.ref} is not the researcher's answer on {item.column}")
                plain = answer.choice.strip().lower()
                before = {KNOWN_BEFORE: True, KNOWN_AFTER: False}.get(plain)
                if before is not None and before != item.known_before:
                    raise ValueError(f"the researcher answered {plain} for {item.column}")
            return [
                record.append(Decision(
                    stop=TIMING, subject=item.column,
                    choice=KNOWN_BEFORE if item.known_before else KNOWN_AFTER,
                    reason=f"{item.reason.strip()} [{item.ref}]"
                    + (f": {item.quote.strip()}" if item.quote.strip() else ""),
                    by=by, based_on=[item.ref] if item in answers else [],
                ))
                for item in columns
            ]  # fmt: skip

        made, refs = await run(work)
        return Result({"settled": {d.subject: d.choice for d in made}}, refs=refs)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Note the leads not pursued",
    )
    async def question_note_leads(notes: list[LeadNote]) -> Result:
        """Keep why a lead of the data handoff is not pursued, when the reason is worth a reader's
        time: an artefact of how the data was collected, a signal your own analysis took apart.
        Nothing is owed for the others: code lists what no question rests on. That a lead does
        not answer the question you have in mind is no reason: it may change that answer (for
        whom, when, under what condition), or be a question of its own (question_propose).
        ``lead``: its id as question_read_data or the
        phase text lists it (a pattern or finding id, or ``<run>#<condition>`` for a subgroup or
        rule a mining run kept, or ``column:<name>`` for a column the handoff ties to the outcome
        that no search took in, when you do not search it yourself)."""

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
    async def question_read_data(part: str = "") -> Result:
        """What the data stage settled, and its whole handoff at once (``package``): the
        dictionary, every finding by kind with its numbers (relations to the outcome, drift and
        change points over time, columns that move together, codes, limits), the patterns, the
        subgroups and rules its mining kept, the looks, limitations, constraints, timing and the
        directions it left. Read all of it before you open a question: each item's id is what a
        question rests on (refs), and read_input gives an item whole. Also the data version, its
        columns and their confirmed roles, whether a person confirmed the domain, what its checks
        found (``issues``:
        carry them as limitations, never build a question on a column they make unusable) and
        the checks it skipped for want of an outcome. Consult this when the Run has a data
        input. In a literature-only Run, frame a question from the selected documents and
        literature without dataset columns. Ask for a missing domain only when it matters to the
        question. ``part``: once you have read the whole, one part of it by the name it has here
        (such as ``package``, ``leads``, ``issues`` or ``dictionary``)."""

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
                # the data stage's understanding: where the domain came from, what stays
                # unknown and what was done to the data before it came
                "understanding": (record.facts or {}).get("context"),
                # the patterns its registry marked worth a research question: leads, not
                # questions; each traced to the run that found it
                "opportunities": [
                    {
                        k: p.get(k)
                        for k in (
                            "id",
                            "description",
                            "columns",
                            "run",
                            "claim",
                            "status_reason",
                            "question",
                        )
                    }
                    for p in (record.facts or {}).get("patterns") or []
                    if p.get("status") == "opportunity"
                ],  # fmt: skip
                "looks": len(data.looks),
                "candidates": [
                    {"text": c.text, "source": c.source, "columns": list(c.columns)}
                    for c in data.candidates
                ],
                "handoff_holds": {
                    k: len((record.facts or {}).get(k) or [])
                    for k in ("analyses", "findings", "patterns")
                },
                "leads": fit_leads(data_view.leads(record)),
                "leads_unused": fit_leads(data_view.unused_leads(record)),
                "package": fit_package(data_view.package_map(record)),
                "package_parts_unopened": data_view.unopened_parts(record),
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
                "known_before_outcome": data.known_before,
                "phase": phases.PLAN.current(record),
            }

        found, _ = await run(work)
        if part and part not in found:
            raise Refused(f"no part {part}: one of {', '.join(found)}")
        return Result({part: found[part]} if part else found)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Record information needed from Data Workspace",
    )
    async def question_record_data_need(
        topic: Literal[
            "dictionary",
            "profile",
            "findings",
            "transformations",
            "candidates",
            "patterns",
            "analyses",
            "constraints",
            "exposure",
        ],
        query: str,
        reason: str,
    ) -> Result:
        """Record what the pinned Data publication could not answer and why it matters.

        The need goes into requests_back in the question package. A Data Workspace can later run the
        work under its own data rules and publish an updated result for review.

        The need travels with the package and nobody acts on it before then. When recorded values
        look wrong and the answer turns on them (its sign changes with how they are treated), ask
        the researcher before more work is built on them (ask_researcher, stop values): show a few
        of the values and ask what they know of how they were entered.
        """
        if not query.strip() or not reason.strip():
            raise Refused("Name the information needed and the decision it would inform.")

        def work(record, _data):
            if record.data_handoff is None:
                raise Refused("No verified Data publication is bound to this Run.")
            answer = store.read_facts(record, topic, query, 0)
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

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Record the purpose")
    async def question_write_purpose(use: str, if_a: str, if_b: str, users: str = "") -> Result:
        """Record, in the researcher's own words, what the answer is for (``use``, for ``users``)
        and what answer A and answer B each lead to. Their brief, what they told the data stage
        and their answer at the goal stop all count as said: write it as soon as one of them says
        it, without asking again; never invent it. When a tie or an undecided result is
        a likely answer, ask what they would do then and keep it in ``use``. Same action
        for A and B is kept and shown as a warning. Aim for an objective of 20-30 words only
        when this preserves the researcher's own words and meaning; never shorten an exact quote
        or omit a qualification to meet a word count."""

        def write(r, _d):
            if framing.purpose(r) is not None and any(
                q.main and q.chosen_by for q in r.items(Question)
            ):
                raise ValueError(
                    "the main question was chosen for the purpose on record: propose the change "
                    "with question_request_refocus"
                )
            return framing.write_purpose(r, use=use, if_a=if_a, if_b=if_b, users=users, by=by)

        made, refs = await run(write)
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
        limit: int = 25,
        purpose: Literal["map", "counterevidence"] = "map",
        target: str = "",
        year_min: int = 0,
    ) -> Result:
        """Search the open literature for ``queries`` (one idea each, in English, a few key terms
        rather than a sentence). Search for each open direction, not for one question: the concepts
        of each in their several names, what the data handoff and your analyses showed (a signal, a
        group, a change over time) and what could explain it, the dataset's name, the methods'
        names, the outcome's field. A source such as arXiv returns only the papers holding every
        term, so a long query finds little there: widen with more short queries, not longer ones.
        When the data's documents name the study it was published with, search that title or its DOI
        too: the review holds the data's own paper. Every paper found goes on the record with the
        search's log, so each keeps a status (not screened until you screen it) and code counts the
        review's flow. ``limit``: papers per query from each source, as many as the question needs;
        a source answers up to its own maximum. Returns the papers new to this review (id, title,
        year, doi, open: an open copy whose full text question_read_fulltext reads), the first ones
        listed; read them with their abstracts, page by page, with question_read_papers. Titles come
        framed as text from outside. Use purpose=counterevidence to find null, mixed or opposing
        results and set target to the claim or question you want to challenge."""
        if not queries:
            raise Refused("name at least one query")
        if purpose == "counterevidence" and not target.strip():
            raise Refused("Name the claim to test against contrary evidence.")
        policy = await public_policy()
        literature = await literature_of(context.app_state, context.workspace_id)
        report, filters = await literature.search(
            queries, limit=max(1, limit), year_min=max(0, year_min)
        )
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
        paper_ids: list[str],
        directions: list[Literal["references", "cited_by"]],
        limit: int = 20,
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
        literature = await literature_of(context.app_state, context.workspace_id)
        if not literature.follows_citations:
            raise Refused("no source of this review can follow citations")
        report = await literature.chase(seeds, directions, limit=max(1, limit))
        out = await logged(
            report,
            [f"{d}:{i}" for i, _ in seeds for d in directions],
            policy,
            purpose="citations",
            filters={"limit": max(1, limit)},
        )
        followed = {i for i, _ in seeds}
        if left := [i for i in paper_ids if i not in followed]:
            out["not_followed"] = {"papers": left, "why": "they have no DOI"}
        return Result(out)

    unreadable: set[str] = set()  # copies that could not be fetched: not tried again on every page

    async def fetch_ahead(papers: list[FoundPaper], asked: list[str]) -> dict[str, str]:
        """The open copies of ``papers`` nearest the questions, fetched side by side and kept on
        the record: whether each can be read, by paper. One at a time, each chosen before anyone
        knew, 12 of 14 readings of a live run failed."""
        read, scoped_run = await look(lambda r: (review.fetched_texts(r), r.run_id))
        near = screening.closeness(papers, asked)
        wanted = sorted((p for p in papers if p.oa_url and p.id not in read
                         and p.id not in unreadable),
                        key=lambda p: -near[p.id])[:FETCHED_AHEAD]  # fmt: skip
        fetch = getattr(context.app_state, "question_fulltext", None) or _fetch_fulltext
        got = await asyncio.gather(*(fetch(p.oa_url) for p in wanted), return_exceptions=True)
        texts = {
            p.id: FullText(paper=p.id, url=p.oa_url, text=t, by=by, ahead=True)
            for p, t in zip(wanted, got, strict=True)
            if isinstance(t, str) and t
        }

        def save(record, _data):
            if record.run_id == scoped_run:
                kept = review.fetched_texts(record)
                for i, made in texts.items():
                    if i not in kept:
                        record.append(made)

        if texts:
            await run(save)
        unreadable.update(p.id for p in wanted if p.id not in texts)
        return {
            **{p.id: "ready" for p in papers if p.id in read},
            **{p.id: "ready" for p in wanted if p.id in texts},
            **{p.id: "not readable" for p in papers if p.id in unreadable},
        }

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
        With ``screening_round``, list reports eligible for the round and still needing a decision;
        for full_text those with an open copy closest to the open questions come first (an order,
        not a limit: any eligible report can be read). With the abstracts, the open copies nearest
        the questions are fetched together: ``full_text`` says "ready" (question_read_fulltext
        opens it at once) or "not readable", so you choose what to read whole knowing it.
        After saving decisions, request the first page again because resolved reports drop out."""

        def work(record):
            plan = review.protocol(record)
            rounds = screening.decisions(record, plan.id) if plan else {}
            asked = [q.text for q in proposals.questions(record)]
            return review.found(record), review.statuses(record), rounds, asked

        found, status_of, rounds, asked = await look(work)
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
            if screening_round == "full_text":  # few are read whole: the closest come first
                near = screening.closeness(eligible, asked)
                eligible.sort(key=lambda p: (not p.oa_url, -near[p.id]))
            eligible.sort(key=lambda paper: "project_documents" not in paper.providers)
            chosen = eligible[page_start : page_start + page_size]
        counts = dict(sorted(Counter(status_of.values()).items()))
        papers = [
            _compact(p, code, status_of[p.id])
            if screening_round == "title"
            else _read(p, code, status_of[p.id])
            for p in chosen
        ]
        if screening_round != "title":
            fetched = await fetch_ahead(chosen, asked)
            papers = [{**shown, **({"full_text": fetched[p.id]} if p.id in fetched else {})}
                      for shown, p in zip(papers, chosen, strict=True)]  # fmt: skip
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
            intake = record.question_intake or {}
            return {
                **result,
                "questions": [
                    {"id": q.id, "text": q.text, "main": bool(q.main and q.chosen_by)}
                    for q in proposals.questions(record)
                ],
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
        literature = await literature_of(context.app_state, context.workspace_id)
        report = await literature.lookup(wanted)
        out = await logged(report, [f"doi:{d}" for d in wanted], policy, purpose="lookup")
        got = {normalise_doi(p.doi) for p in report.papers if p.doi}
        if missing := [d for d in wanted if normalise_doi(d) not in got]:
            out["not_found"] = missing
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
            text = content.strip()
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
    async def question_read_fulltext(paper_id: str, start: int = 0, find: str = "") -> Result:
        """Read a selected document or an open-access paper's full text, to judge what the study did
        and found beyond its abstract and to quote it. The text is fetched once from the address its
        source gave, only from open-access hosts, and kept on the record, so a quote of it is
        checked by code. ``total`` is its length: read on from ``next``, or give ``find`` (a word of
        an open question, a method, a table, the dataset's name) to list where the paper speaks of
        it and read from that ``start``. What a paper found on your questions stands in its results,
        discussion and appendices: read those before you say it does not report something. Record
        the resulting full-text screening with question_screen_round. An unavailable copy gives a
        reason to record in that round. Its abstract can still be used, with its limitation (a
        systematic review once the full text is recorded unavailable)."""
        found, read, protocol, scoped_run = await look(
            lambda r: (review.found(r), review.full_texts(r), review.protocol(r), r.run_id)
        )
        paper = found.get(paper_id)
        if paper is None:
            raise Refused(f"no paper {paper_id} in this Workspace's searches")
        kept = read.get(paper_id)
        ahead = None if kept else (await look(review.fetched_texts)).get(paper_id)
        if kept is None:
            local = next(
                (source["source_id"] for source in paper.source_records
                 if source.get("provider") == "project_documents"),
                None,
            )  # fmt: skip
            url = local or paper.oa_url
            if ahead is not None:
                url, text = ahead.url, ahead.text
            elif local:
                text = await context_engine.document_text(
                    context.app_state, context.workspace_id, local
                )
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
                            "next_action": (
                                "Record full_text as unavailable with the same reason. Its "
                                "abstract can still be used with its limitation: note "
                                "the result it reports (question_note_paper, read abstract)."
                                if paper.abstract
                                else "Record full_text as unavailable with the same reason."
                            ),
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
        if find.strip():
            spots = fulltext.places(kept.text, find)
            return Result(
                {"find": find, "places": [{**s, "text": frame(str(s["text"]), code)}
                                          for s in spots[:PLACES]],
                 "more": max(0, len(spots) - PLACES), "total": len(kept.text)},
                refs=[objects.ref("literature.full_text_excerpt", paper_id, kept.version)]
                if spots else [],
            )  # fmt: skip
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
        Papers set aside for one reason go in one item: the first as ``paper_id``, the others in
        ``also``; a round of titles is then a few items, not one for each paper.

        Use criterion IDs like include_1 or exclude_2. A broad title may stay pending and move
        to abstract. A missing abstract or inaccessible full text is unavailable with a reason.
        Review eligible sources into cards after the screening rounds. Aim for a specific
        screening reason of 10-15 words when the criterion and uncertainty remain clear.
        """
        result, refs = await run(
            lambda record, _data: screening.batch(
                record, round_name=round_name, items=studies, by=by
            )
        )
        return Result(result, refs=refs)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Note a paper read")
    async def question_note_paper(
        paper_id: str,
        read: Literal["title", "abstract", "full_text"],
        keep: bool,
        criterion: str,
        reason: str,
        findings: list[PaperFinding] | None = None,
        bears_on: list[Bearing] | None = None,
        stance: Stance = "",
        appraisal: PaperAppraisal | None = None,
        no_finding: str = "",
    ) -> Result:
        """Once you have read a paper, say in one note all the review keeps of it; code writes the
        screening of each round up to ``read``, its card, its findings and appraisal. ``keep`` with
        ``criterion`` an include line of the protocol (its id or text), or set aside with an exclude
        line, and ``reason``. A paper kept gives ``findings``: each result that bears on an open
        question or on what the data showed, with the passage that reports it, copied word for word
        (a result, never a method), its ``effect`` and ``uncertainty`` as the paper gives them. Look
        first for the numbers on a question's own quantity, or from which it can be computed (its
        tables, its sensitivity analyses, a split like the study's), and for what it says its sample
        could not tell apart; ``bears_on``: what its results show for the candidate answers it
        speaks to; a paper that opens or overturns a direction is a question to open or revise
        (question_propose). ``stance``: whether it goes with what the data showed on the direction
        it speaks to, against it, both (mixed) or neither (neutral); ``appraisal``: its design, risk
        of bias, whether it applies to this data, and why. A paper kept with nothing usable gives
        ``no_finding``: what it lacks. A note that does not hold is refused whole, with why. Screen
        many papers on their titles at once with question_screen_round. Aim for a screening
        reason of 10-15 words without losing the criterion or uncertainty; copy quotes exactly."""
        if stance and stance not in STANCES:
            raise Refused(f"stance is one of {list(STANCES)}")
        made, refs = await run(lambda r, _d: paper_note.note_paper(
            r, paper_id=paper_id, read=read, keep=keep, criterion=criterion, reason=reason,
            by=by, findings=list(findings or []), bears_on=list(bears_on or []), stance=stance,
            appraisal=appraisal, no_finding=no_finding,
        ))  # fmt: skip
        return Result(made, refs=refs)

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
        (``review_reason``). Once studies were screened, a change of a line sets their screening
        aside: they are screened again on the new lines. Say in ``reason`` why. Show the
        criteria to the researcher; they may change them."""

        def work(r, _d):
            def screened(protocol) -> set[str]:
                return {p for p, _ in screening.decisions(r, protocol.id)} if protocol else set()

            before = screened(review.protocol(r))
            made = review.write_protocol(
                r, include=list(include), exclude=list(exclude or []),
                queries=list(queries or []), by=by, reason=reason, kind=review_kind,
                kind_why=review_reason, stopping_rule=stopping_rule,
                staged=r.question_intake is not None or bool(stopping_rule),
            )  # fmt: skip
            return made, sorted(before - screened(made))

        (made, again), refs = await run(work)
        return Result(
            {
                "protocol": made.id, "version": made.version,
                "criteria": screening.criteria(made),
                **({"to_screen_again": again} if again else {}),
            },
            refs=refs,
        )  # fmt: skip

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

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Record a gap")
    async def question_add_gap(
        kind: GapKind,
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
        this scope". ``justification``: what is known and which studies establish it, what remains
        open and what shows it does, and what this study would add; a run needs both.
        ``replaces``: the id of the gap this one is a new wording of. Aim for
        one sentence for ``text``, retaining the scope and uncertainty in their own fields."""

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
        family: Family,
        why_it_matters: str = "",
        targets_json: str = "{}",
        unit: str = "",
        population: str = "",
        done_when: str = "",
        refs: list[str] | None = None,
        replaces: str = "",
        assigned: str = "",
    ) -> Result:
        """Open a question, at any time: from the data handoff, from your own analysis, from a
        paper. Open each direction that could teach something different, not one question
        reworded, and none only to have another beside the first. ``refs``: the ids that opened
        it (items of the data handoff, your run ids, cards, findings, ``column:<name>``,
        documents). ``replaces``: the open question this is a new version of; what you leave
        empty is kept and the refs of both are, so a paper or an analysis that changes a question
        changes it here (question_withdraw takes one back). ``family``: describe, monitor,
        measure, explore, structure, compare, associate, predict, effect or other. Which of two
        models, encodings or algorithms predicts the target better is a predict question (target,
        predictors): the methods are not a column, so it is never a compare of groups.
        ``targets_json``: the columns by role, e.g. {"outcome": ["y"], "exposure": ["pdays"]};
        a predict question takes {"target": ["y"], "predictors": [...]}.
        When the source says the exposure was given at random (an experiment, an A/B test), the
        researcher's "does it raise, lower or change" is an effect question: ask it as they did,
        with ``assigned`` the passage the data dictionary quotes for that column, word for word.
        ``done_when``: what answer settles the question (its completion criteria); a question
        without it stays open in the question phase. When the groups differ in what else drives the
        outcome and the researcher will act on the difference, ask for the difference between
        comparable units and name what is held equal in ``targets_json`` (``covariates``); the
        plain averages go beside it. That no row can prove a cause limits what the answer means,
        and is no reason to ask for less. Code sets the ceiling of the claim and refuses a question
        the data cannot carry; it tells you why. Propose, never choose: the researcher picks the
        main question after the synthesis, and the others go on with the handoff. Aim for
        15-25 words for ``text`` and one or two sentences for ``why_it_matters``, using plain
        English without repeating the question. Preserve qualifications and all required details
        over these length targets."""
        targets = _json(targets_json, "targets_json")
        opened_by = list(refs or [])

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
                refs=opened_by,
                replaces=replaces,
                assigned=assigned.strip(),
            )

        made, refs = await run(work)
        return Result(
            {
                "question": made.id,
                "refs": made.refs,
                "ceiling": made.ceiling,
                "why_not_higher": made.ceiling_reasons,
            },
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
        """Give plausible answers to an open question, the main one above all.

        Give the leading answer and each rival the evidence supports, up to 4 in all, built from
        the data handoff and the literature together; when the evidence leaves fewer real rivals,
        say which rival is weakest and why rather than pad. Candidates differ in what explains the
        result and rest on different parts of the evidence: "A wins", "B wins" and "no difference"
        are the outcomes of
        one test, so they are one candidate. Give each a mechanism, a predicted observation, what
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
        candidates when checked evidence arrives. The result names, for each candidate, the
        findings and patterns of the data handoff on its columns it does not cite: cite one
        rather than compute it again, or say how your analysis differs.
        These drafts carry an exploratory assurance level. Aim for a 20-30 word claim, a
        one- or two-sentence rationale, and a one-sentence feasible test method when the
        candidate fields support them. Do not invent a title or other field.
        """
        near: dict[str, dict[str, str]] = {}

        def work(record, data):
            made = hypothesis_candidates.propose(record, data, question_id, candidates, by=by)
            for item in made:  # what the data stage computed on its columns, not cited
                near[item.id] = data_view.on_columns(record, item.columns, item.refs)
            return made

        made, refs = await run(work)
        return Result({
            "question": question_id, "assurance": "exploratory",
            "candidates": [{"id": item.id, "statement": item.statement, "look": item.look,
                            "package_on_its_columns": near.get(item.id, {})}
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
        prediction: Prediction | Literal[""] = "",
        refuted_if: str = "",
        secondary: list[str] | None = None,
        columns_json: str = "{}",
        sesoi_json: str = "",
        reasoning: list[str] | None = None,
        grounds: list[str] | None = None,
        rival: bool | None = None,
        rival_prediction: str = "",
        replaces: str = "",
        test_json: str = "",
    ) -> Result:
        """Propose a hypothesis for a question, as the last link of a chain. Every question holds
        2 to 4, a main one and its rivals, a describe question too: what the description will
        show, and a rival predicting a different pattern on the same rows. A theory rests on a
        kept card with a checked quote; when no card explains the claim, cite the kept card that
        best frames it (how the records are made, what the measure means, what the domain is
        known to show) and say in the limits that no general theory is stated. Never leave a
        question with no hypothesis to go on: the handoff refuses it.
        ``form``: effect (a factor changes the outcome), performance (a model predicts at least
        this well), structure (the data holds these groups or this shape) or equivalence (two
        things differ by less than what matters).
        For an effect, associate or compare question, do not use ``performance`` to mean one
        treatment or learning method performs better: the handoff validator reserves it for
        predictive models. Select a form that accurately describes the claim: ``effect`` for a
        substantive directional difference, ``equivalence`` only for a bounded difference smaller
        than a justified meaningful margin, or ``structure`` for a structural claim. A comparison
        does not by itself establish causation; retain its original claim ceiling and limits.
        If an existing hypothesis has the wrong form, propose a corrected new version using
        ``replaces``; retain its statement, grounds, rival and uncertainty unless evidence justifies
        a change. If no form faithfully describes it, explain the limitation rather than relabel it
        just to pass the handoff validator.
        ``theory`` with ``theory_grounds`` (ids of kept cards with a
        checked quote), the ``mechanism`` here, and ``secondary`` predictions nobody looked at.
        ``prediction`` (one of "> 0", "< 0", "!= 0"; "≈ 0", inside the size that matters on both
        sides: "between -250 and 250"; or short of it on one side only, however far the other
        way, "< size" and "> -size": "it brings in less than it costs")
        on the pair of columns of the question's
        family (effect, associate, compare; a predict, describe or structure question has no pair:
        leave it out and give "direction" in ``test_json``): code then writes what would refute it,
        so leave ``refuted_if`` out; without a pair, state ``refuted_if`` in words. ``sesoi_json``:
        {"value", "metric", "source"}: the smallest effect that matters to the decision, as the
        researcher gave it, or yours with where it comes from, never from the effect seen (a
        cost the difference has to cover is one, in whichever hypothesis
        measures that difference, whether or not the data can show a cause).
        ``rival``: a rival explanation, with ``rival_prediction`` saying how
        its prediction differs. ``grounds``: kept cards with a checked quote, or the ids of the
        data handoff's analyses, findings and patterns it rests on; the result names those on
        its columns it does not rest on. Code computes whether it is stated before or after its
        columns were looked at.
        ``candidate_id``: grow the hypothesis from one of the question's exploratory candidates.
        What you leave out (statement, mechanism, columns, what would refute it) is taken from
        the candidate, and what it cannot give, a general theory or a predicted direction, is
        carried in the hypothesis's limits: develop the strongest candidate this way rather than
        defer, and sharpen it later with a new version.
        ``replaces``: to revise a hypothesis (new grounds, a sharper prediction, a source that
        left the review), the id of the current one: the new one is its next version, and the
        question still holds the same hypotheses. Without it, a new hypothesis is added.
        ``test_json``: what design is to test, in the shape the question takes, {"quantity": what
        is measured to judge it (a contrast and what it holds equal, a model's score on held-out
        rows, a structure's stability, a rate), in its unit: the difference with those things
        held equal, not how far it moved from the plain one, which nobody decides on; the model,
        the interval and what to do with missing values are
        design's to choose, so your pilot's stay in the pilot; "unit":
        what one independent unit is and how rows group; "rows":
        which rows test
        it and whether their split allows it (say so plainly when it does not, and what data
        would); "supports", "refutes", "undecided": the result for each, said of the
        quantity alone: a doubt about the data that nothing at hand can settle (where a price came
        from, a unit nobody wrote down) is an assumption the answer names, in "rows". Put as a
        condition it leaves every result undecided, and the researcher without the answer their
        rows give; what the quantity becomes if the assumption fails is a check design can run;
        "decision": what each
        result changes for the purpose; "direction": which way the quantity is predicted to go
        ("> 0", "< 0", "!= 0"; "≈ 0" when "supports" asks for both sides, inside -sesoi and
        sesoi; "< size" or "> -size" for one side only,
        never "< 0", which says the quantity is negative). Design writes the plan's rule from it
        and nobody can change it there: when Design says the rule is not the question's, it is
        this field you correct, with ``replaces``, and hand on. It is required
        when no prediction is given, except for a
        structure; "expected": {"estimate", "low", "high", "run"}, where your own analysis puts
        the quantity, in the unit of the sesoi, whenever one ran; "needs_new_data": true when no
        row of this study can test it; "against": for a model, the smaller sets of columns it
        must also do better than, [{"id", "label", "columns"}], smallest first, each held by the
        next and the last by the predictors: name here every rival that says fewer columns are
        enough, since design compares only what is named here, not what "quantity" describes}.
        The sesoi says what size would change the decision, never what you predict: predict what
        your analysis and the papers show. When they show a
        difference too small to matter, that is the main hypothesis (form equivalence), as useful
        to the decision as a winner; code compares the two and says so (``reading``). When the
        precision these rows give leaves the test undecided whatever is true, change what is
        tested (a quantity measured more precisely, a paired or pooled comparison, a wider scope,
        a size the researcher accepts) before it is handed on; when nothing does, say so in
        "rows", and have "decision" name the option the researcher takes if the result is
        undecided. A unit on
        both sides of a split leaves the training rows: it does not stop the test. With a
        direction and no sesoi (none was settled with the question's choice, and no document or
        answer of theirs gives one), ask the researcher what size would change their decision
        (ask_researcher, stop sesoi); if they do not know, set it yourself from the literature or
        what is at stake and say why in its ``source``. A rival
        worth a hypothesis is one whose prediction differs in what could be observed, not
        the main hypothesis with its sign flipped, and that cannot be true together with it on
        the rows this study has: name the observation that comes out
        differently if the rival's mechanism is the true one (the difference
        appears only in some periods, groups, sizes or models; it vanishes once
        something is held; another quantity moves), and test that. A pilot of the same quantity
        (question_run_code) is the ground a comparison needs, never of the size that matters: that
        one comes from the decision. A rival needs no size.
        With ``replaces``, what you leave out is kept from the version it replaces.
        In plain English, aim for a 20-30 word ``statement``, a one- or two-sentence rationale, a
        one-sentence test method, and one or two sentences for each limitation where those fields
        are supported. Avoid repeating boilerplate across sections. Lengths are guidance, not
        constraints: preserve exact quotes, mathematical thresholds, uncertainty, alternatives,
        evidence, exploratory or deferred status, and every mandatory detail."""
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

        near: dict[str, str] = {}
        ideas: list[dict[str, str]] = []

        def work(record, data):
            made = proposals.new_hypothesis(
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
            # what the data stage computed on its columns that it does not rest on
            near.update(data_view.on_columns(record, made.columns, made.grounds))
            ideas.extend(
                {k: c[k] for k in ("id", "statement", "distinguishes")}
                for c in hypothesis_candidates.ungrown(record, question_id)
            )
            return made

        made, refs = await run(work)
        return Result(
            {
                "hypothesis": made.id,
                "look": made.look,
                "looked": made.looked,
                "refuted_if": made.refuted_if,
                "reading": rules.against_pilot(made),
                "package_on_its_columns": near,
                # the study's other explanations, shown while they can still become rivals
                **({"ideas_not_taken_up": ideas} if ideas else {}),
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
        """A reviewer on another model challenges the work and scores it 1 to 10 on data,
        literature, testable, purpose and novelty. It takes a few minutes and changes nothing.
        Before the researcher chooses the main question, it is on the open questions: a stronger
        lead no question takes up, a question these rows cannot answer, an answer that changes no
        decision; revise or take back a question for a point that holds, then ask for the choice:
        the card shows each question's points and scores, and nothing is owed to answer. Once the
        question is chosen and its hypotheses drafted, it is on the candidates and hypotheses
        before they are fixed: a stronger lead, a missing rival, a test that cannot run as
        specified, evidence used beyond what it shows; a question challenged before the choice
        is not reopened. Recheck each of these points on the data and answer it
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
                "stage": made["stage"],
                "state": made["state"],
                "reason": made.get("reason", ""),
                "points": [{"index": i, **p} for i, p in enumerate(made.get("points", []))],
                "scores": made.get("scores", []),
                "set_aside": made.get("set_aside", []),
            }
        )

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Answer a challenge")
    async def question_answer_challenge(answers: list[ChallengeAnswer]) -> Result:
        """Answer the points of the latest challenge after rechecking them on the data, as many at
        once as you have: each ``accepted`` once the work is changed for it (a new question
        version, a hypothesis revised, a rival added), or ``rejected`` when the recheck shows it
        does not hold; ``reason``: what the recheck found; ``evidence``: the ids read, among them
        what the point rests on and, for an acceptance, the id of the work changed for it. A batch
        that does not hold is refused whole. Once every point is answered, the reviewer rereads
        each answer against the work as it now stands, at once, and the result says which points
        it found resolved: change the work for one that is not and answer it again. One the work
        cannot resolve with the data and tools at hand is left open with why; the researcher
        decides, and it is carried as a limitation of the handoff. Aim for one sentence for each
        resolution reason and one or two sentences for a limitation, without omitting the
        recheck, uncertainty, evidence or why a point remains open."""
        from logos_question import challenge as core

        from management.core.errors import APIError
        from management.workspace.question import challenge

        if not answers:
            raise Refused("answer at least one point")

        def work(r, _d):
            made = [core.answer(r, a.index, a.verdict, a.reason, list(a.evidence), by)
                    for a in answers]  # fmt: skip
            found = core.latest(r)
            due = not core.unanswered(r, found) and core.recheck_due(r, found)
            return made, due

        (made, due), refs = await run(work)
        out: dict[str, Any] = {"answered": [m.subject for m in made]}
        if due:
            async with study_reads(context.app_state, context.workspace_id) as db:
                workspace = await db.get(Workspace, context.workspace_id)
            try:
                checked = await challenge.recheck(context.app_state, workspace, context.user_id)
            except APIError as error:
                out["recheck"] = f"the reviewer could not reread the answers: {error}"
            else:
                out["recheck"] = {"id": checked["id"], "state": checked["state"],
                                  "reason": checked.get("reason", ""),
                                  "verdicts": checked.get("verdicts", [])}  # fmt: skip
        return Result(out, refs=refs)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Take back a question")
    async def question_withdraw(question_id: str, reason: str) -> Result:
        """Take back one of your open questions: a duplicate, or a direction the data or a paper
        closed (to change one you still hold, propose its new version with ``replaces``).
        ``reason``: what closed it, in one sentence; the handoff carries it. Never the chosen
        main question or one the researcher wrote."""
        made, refs = await run(lambda r, d: proposals.withdraw_question(r, question_id, reason, by))
        return Result({"withdrawn": question_id, "decision": made.id}, refs=refs)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Withdraw a hypothesis")
    async def question_withdraw_hypothesis(hypothesis_id: str, reason: str) -> Result:
        """Withdraw one of your current hypotheses: a duplicate, or a draft you no longer hold
        (to change one you still hold, propose its new version with ``replaces``). A draft whose
        chain is incomplete (no theory grounded in a checked card) is repaired with ``replaces``,
        not withdrawn: a question needs 2 to 4 hypotheses to be handed off. ``reason``: why, in
        one sentence. It stays on the record, out of the current set."""
        made, refs = await run(
            lambda r, d: proposals.withdraw_hypothesis(r, hypothesis_id, reason, by)
        )
        return Result({"withdrawn": hypothesis_id, "decision": made.id}, refs=refs)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Name threats and rivals")
    async def question_name_threats(
        question_id: str, threats: list[str], rivals: list[str] | None = None
    ) -> Result:
        """For a compare, associate or effect question: what else could explain its answer
        (confounders, selection, reverse direction, measurement) and the rival theories
        (left out: those named before stay). Then settle them (stop ``rivals``)."""
        made, refs = await run(
            lambda r, d: proposals.name_threats(
                r, d, question_id, list(threats), None if rivals is None else list(rivals)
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
        own = made.response == "method" and asked.extra["stop"] in ASSISTANTS
        taken = next((o for o in asked.options if o.recommended), None)
        decision = Decision(
            stop=asked.extra["stop"],
            subject=_subject(asked.extra["stop"], asked.extra["subject"]),
            choice=made.text,
            reason=taken.consequence if own and taken else asked.question,
            known=not own,
            by=by if made.response == "method" else str(context_of_tool.user_id),
        )

        def work(r, _d):
            sized = proposals.size_said(r, decision.subject, made.text)
            if decision.stop != phases.SESOI or sized is None:
                return r.append(decision)
            return r.append(decision.model_copy(update={"size": sized}))

        saved, refs = await run(work)
        made.data |= {"answer": saved.choice, "known": saved.known, "decision": saved.id}
        made.refs = refs

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Record your answer",
    )
    async def question_record_answer(
        question: str,
        stop: str,
        subject: str,
        known: bool,
        decide: str = "",
        because: str = "",
        size: Sesoi | None = None,
    ) -> Result:
        """``question``: the text of your question as you asked it (never their answer).
        Record the researcher's answer in their own words (Other) to ``question`` as the
        decision at ``stop`` on ``subject``. ``known`` true: their words stand as their decision.
        False, whenever they say they do not know ("I don't know" is never a decision of theirs)
        or the documents do not say: the decision is yours.
        Not knowing is not a no, nor a reason to stop. Weigh what you have (what the column means,
        how the data was collected, your analyses, the literature, what each choice risks), take
        the most likely or most useful reading, and give it in ``decide``, with ``because``: what it
        rests on and what would change it. It is kept as your judgement, never as their answer.
        At stop timing ``decide`` is before or after: think of the moment the prediction is made
        and ask whether someone could know the value then (one they plan, set themselves, or read
        from an earlier release counts as known). That no document confirms it is not a reason
        for after: after needs a reason it could not be known. When it stays close, take before
        and check whether your result holds without it. When the columns asked together differ,
        call once per group, its columns in ``subject``. At stop sesoi give ``size``: the number
        their words give or confirm (or you decide), its unit and its source; the answer replaces
        the size agreed before, so without ``size`` none is agreed any more."""
        if stop not in STOPS:
            raise Refused(f"stop is one of {sorted(STOPS)}")
        given = await ask_flow.own_words(context.app_state, context.workspace_id, question)
        if given is None:
            raise Refused("the researcher has not answered this question in their own words")
        words, arguments = given
        subject = _subject(stop, subject or str(arguments.get("subject") or ""))
        decide, because = decide.strip(), because.strip()
        if not known and not (decide and because):
            raise Refused("they do not know: decide it yourself (decide) and say why (because)")
        if not known and stop == TIMING and decide not in (KNOWN_BEFORE, KNOWN_AFTER):
            raise Refused(f"at timing, decide is {KNOWN_BEFORE} or {KNOWN_AFTER}")
        decision = Decision(
            stop=stop, subject=subject, choice=words if known else decide,
            reason=question if known else because, known=known,
            by=str(context.user_id) if known else by,
            size=size if stop == phases.SESOI else None,
        )  # fmt: skip
        saved, refs = await run(lambda r, _d: r.append(decision))
        told = {} if stop != phases.SESOI else {
            "size_agreed": saved.size.model_dump() if saved.size else None
        }  # fmt: skip
        return Result(
            {"decision": saved.id, "known": known, "answer": saved.choice, **told},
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
            "data_handoff": draft.data_handoff.model_dump() if draft.data_handoff else None,
        }
        if (document.get("critique") or {}).get("repair_note"):
            data["hand_on_needs"] = (
                "The study changed after its review. Hand it on with question_request_handoff, "
                "whose summary says what changed; a researcher who hands it on writes it."
            )
        return Result(data, words=_strings(data))

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Preview the handoff",
        current=True,
    )
    async def question_preview_handoff() -> Result:
        """Preview the current package and get its basis for question_request_handoff, from the
        Critique phase on.

        If a compare, effect or associate question is blocked because its hypotheses use
        ``performance`` for a difference between methods rather than model prediction, inspect the
        hypotheses and propose semantically faithful replacement versions with the appropriate
        supported form. Preserve evidence and uncertainty; do not change the research question to
        prediction just to pass validation. Recheck the review after material changes and follow
        the normal approval and handoff gates. If no form fits, report the blocker instead.
        """
        return await handoff_preview()

    async def preview_handoff_card(summary: str, basis: str) -> Result:
        proposed = await handoff_preview(summary)
        if proposed.data["basis"] != basis:
            raise Refused("Read the updated handoff before asking for approval.")
        question = proposed.data["question"] or {}
        async with study_reads(context.app_state, context.workspace_id) as db:
            record = await store.load(db, await db.get(Workspace, context.workspace_id))
        # the platform's own unmet checks stay in the package: they name nothing the person knows
        checks = set(phases.PLAN.carried(record))
        limits = [x for x in proposed.data["limitations"] if x not in checks]
        # what the card shows beside the assistant's summary; the package is there to open
        brief = {
            "question": question.get("text"),
            "why_it_matters": question.get("why_it_matters"),
            "expects": [
                {"statement": h["statement"], "wrong_if": h["refuted_if"],
                 "size": {k: h["sesoi"][k] for k in ("value", "metric")} if h["sesoi"] else None}
                for h in proposed.data["hypotheses"]
            ],
            "limitations": _first(limits),
        }  # fmt: skip
        return dataclasses.replace(proposed, data={"brief": brief, **proposed.data})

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
        phase. A brief carries the research forward but cannot start a design input.
        The Design Workspace evaluates the protocol, data permissions and confirmation level for a
        hypothesis. ``summary``: what is handed (the main question and its
        hypotheses, or the stop and its reason) and the limits it carries. Use the basis returned by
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
            record = await store.load(db, workspace)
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
            "refocus": "question_request_refocus",
            "change_purpose": "question_request_refocus",
            "handoff": "question_request_handoff",
        }
        action = actions.get(arguments.get("stop")) or actions.get(arguments.get("subject"))
        return f"Use {action} for that Workspace decision." if action else None

    def settles(stop: str) -> bool:
        return stop in ASSISTANTS

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        asks=ask_flow.asks_for(context.app_state, context.workspace_id, plan),
        waits=lambda arguments: (
            not settles(str(arguments.get("stop"))) and ask_flow.waits(arguments)
        ),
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
        picture: Picture | None = None,
        pick: Pick = "one",
    ) -> Result:
        """Ask the researcher at a stop of the stage: ``stop`` is goal (what the answer is for),
        domain (what the data is about, when it is not confirmed), sensitive ("yes" or "no":
        sensitive data or a vulnerable group; read the data handoff first and name what it holds,
        such as personal, financial or demographic columns, recommending the answer they support).
        Domain and sensitive are asked only in doubt: when the brief and the columns make them
        plain (records of objects, no column about a person), use kind method with that answer; a
        column about people is always asked. Never ask what the brief already says. ethics (one of
        the five checklist items as ``subject``: purpose, identify, harm, overreach, transparency),
        ethics_review (the checklist again before the handoff), attribute (a column nobody can
        change, as ``subject``), timing (whether a column is known before the outcome, the column
        as ``subject``, when no document says), values (what recorded values mean or how they were
        entered, the column as ``subject``, when they look wrong and the answer turns on them),
        row_order (whether the rows are in time order),
        sesoi (the smallest difference that would change the decision, the hypothesis or question
        as ``subject``: ask what acting on the answer costs them, or what gain would change what
        they do, never beside the effect the data show; an amount you recommend comes from the
        literature or what is at stake; ask it once for the study: the size of a side comparison
        you set from the one they gave), gap
        (which gap is worth the study), theory or rivals. Gap, theory and rivals ask for research
        training: they do not wait, the option you recommend is recorded as your choice (its
        consequence says why), and the researcher reads it at the handoff. ``kind``:
        self_answerable (refused: look it up), method (you choose, as the recommended option; it
        does not wait, the researcher may change it), fact or value (options with their
        consequences, one recommended: the one you would take). Before a fact, read what the data
        stage's handoff and the documents already show; when they show the answer, say so in
        ``context.seen``, give that answer first and recommend it, so the researcher confirms what
        the evidence shows. Offer "I don't know" only where the evidence leaves the answer open.
        ``scope``: what the question is about; ``blocks``: the tools that wait if it is put off;
        ``detail``: the question explained (what is asked, why it matters, what each option changes), short. The researcher may answer
        in their own words, "I don't know" too: record it with ``question_record_answer``; where
        they do not know you decide, as your own judgement with its reason, never as their answer.
        An answer of fact is checked by the independent critic against the documents and the data
        stage's handoff; when your instructions say it found the answer at odds with them, ask
        again in new words about the context, showing its evidence, with ``follows_check`` set to
        that check's id. Never change their answer yourself."""
        if refusal := operational_question({"stop": stop, "subject": subject}):
            raise Refused(refusal)
        if stop not in STOPS:
            raise Refused(f"stop is one of {sorted(STOPS)}")
        subject = _subject(stop, subject)
        kind = "method" if settles(stop) else kind
        asked = Asked(
            question, kind, context, options, explanation, list(scope or []), list(blocks or []),
            detail, follows_check, picture, pick, extra={"stop": stop, "subject": subject},
        )  # fmt: skip
        made = await ask_flow.ask(context_of_tool, plan, asked)
        return Result(made.data, refs=made.refs)

    context_of_tool = context
    ask_researcher.fn.__doc__ = f"{cleandoc(ask_researcher.fn.__doc__ or '')}{EASY}"

    return [
        ask_researcher,
        question_record_answer,
        question_name_threats,
        question_draw_dag,
        question_write_purpose,
        question_request_choose,
        question_request_correct,
        question_request_refocus,
        question_preview_handoff,
        question_request_handoff,
        question_read_data,
        question_analyse_data,
        question_run_code,
        question_settle_timing,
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
        question_note_paper,
        question_screen_round,
        question_write_protocol,
        question_record_review_scope,
        question_add_gap,
        question_link_study_reports,
        question_compare_evidence,
        question_propose,
        question_withdraw,
        question_propose_hypothesis_candidates,
        question_propose_hypothesis,
        question_withdraw_hypothesis,
        question_request_challenge,
        question_answer_challenge,
        *expectations.toolkit(context),
        *report.tools("question", overview, context, question_results.SECTIONS),
    ]
