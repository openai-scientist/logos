"""The literature survey of a question Workspace, run by code in the background: it starts as soon
as the study has a question, so most of it is done while the researcher reads and answers, and the
assistant waits for what is left of it (``question_survey``).

It searches, opens and reads on its own calls of the assistant's model (``logos_agent.ask``),
spends the project's budget like the assistant, and writes what it finds on the study's record
through the writers a note of the assistant's uses (``logos_question.survey_record``)."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from typing import Any
from uuid import UUID, uuid4

from logos_agent import Refused, Result, Role, ToolSpec, tool
from logos_agent.ask import Asker, Spent
from logos_agent.framing import frame, nonce_for
from logos_data.reads import AGENT, normal
from logos_data.statements import known_of, size
from logos_question import cards, data_view, families, framing, proposals, studies, survey_record
from logos_question.literature import survey
from logos_question.literature.models import Paper, SourceRecord
from logos_question.objects import (
    Decision,
    EvidenceFinding,
    ProposedSources,
    Question,
    SearchRun,
    Survey,
)

from management.workspace import context as context_engine
from management.workspace.configuration import model_config
from management.workspace.models import Workspace
from management.workspace.question import store
from management.workspace.question.literature import literature_of
from management.workspace.record import Actor, append_record, study_reads, study_writes
from management.workspace.review import Background
from management.workspace.run_scope import in_run, run_key
from management.workspace.runs import SURVEY_STARTED
from management.workspace.turns import WorkspaceContext, book_usage, budget_of

logger = logging.getLogger(__name__)

LANGUAGE = (
    "Write every sentence of your own in the language the person writes in, for someone who never "
    "studied statistics: say what a term means instead of the term (that people chose for "
    "themselves, that chance alone could give it). Copy quotes as they stand."
)
#: What the survey's result asks for next: ideas drafted before anything was read or run came out
#: general, and nobody went back to them.
IDEAS = (
    "What you have not done yet, now that there is evidence to draw on. Look for whom it differs: "
    "for each thing the researcher could do, model the exploration rows (question_run_code) so "
    "that what goes with it may differ between kinds of people or cases, one known column at a "
    "time, every contrast counted in comparisons; an average over everyone hides this, and what "
    "shows is a lead, not a result. Then draft what could be behind the answers "
    "(question_propose_hypothesis_candidates), the unusual ones too, each citing the run or the "
    "finding that opened it, and open a question in a direction nobody named where one could "
    "change what they do, saying in why it matters that it is your idea; a doubt about it goes on "
    "the card, for they drop it, not you. Before the card of the choice, talk it over "
    "(ask_researcher at goal, a fact): the two or three things that surprised you most, in "
    "everyday words and with how sure you are, and which of them fits what they have seen."
)
#: characters of the study's documents and of what is known of its columns
DOCUMENTS, COLUMNS = 6_000, 7_000


def surveys_of(app_state) -> Background:
    found = getattr(app_state, "question_surveys", None)
    if found is None:
        found = app_state.question_surveys = Background()
    return found


def _asked(app_state) -> dict[tuple[UUID, str | None], Question]:
    """The question the survey under way in each Run of a Workspace is for."""
    held = getattr(app_state, "question_surveys_asked", None)
    if held is None:
        held = app_state.question_surveys_asked = {}
    return held


def policy_of(record) -> str:
    return (record.question_intake or {}).get("public_sources") or "search_allowed"


def offered(record, question: Question | None) -> ProposedSources | None:
    """The papers a survey asked to read for the question as it is now, in a Run whose researcher
    approves each paper first."""
    of = normal(question.text) if question else None
    asks = reversed(list(record.items(ProposedSources)))
    return next((p for p in asks if of and p.trace.get("survey_of") == of), None)


def approved(record, proposal: ProposedSources) -> set[str]:
    return {i for run in record.items(SearchRun) if proposal.id in run.based_on for i in run.papers}


def stands(record, question: Question) -> Survey | None:
    """The survey made for the question as it is worded now; one made for another wording of the
    same study still stands beside it (``studies.survey_of``)."""
    asked = normal(question.text)
    return next((s for s in reversed(list(record.items(Survey))) if normal(s.asked) == asked), None)


def weighed(made: Survey) -> bool:
    """Whether the evidence was put together; it was not when the model stopped answering."""
    return bool(made.settled or made.unsettled or made.openings or made.sizes)


def about(record, question: Question, documents: str) -> str:
    """What the survey starts from: the person's words, their data and the numbers it is
    described by, never a comparison of the outcome between the groups."""
    facts, purpose = record.facts or {}, framing.purpose(record)
    said = [question.text]
    if purpose is not None:
        said += [f"What the answer is for: {purpose.use}",
                 purpose.users and f"For: {purpose.users}",
                 purpose.if_a and f"If one way: {purpose.if_a}",
                 purpose.if_b and f"If the other: {purpose.if_b}"]  # fmt: skip
    intake = record.question_intake or {}
    said += [str(intake[k]) for k in ("problem", "scope") if intake.get(k)]
    said += [f"{d.stop} {d.subject}: {d.choice}" for d in record.items(Decision)
             if d.known and not d.by.startswith(AGENT)]  # fmt: skip
    said += data_view.stated(known_of(record))
    context = facts.get("context") or {}
    known = {k: context[k] for k in ("domain", "understanding", "history", "datasheet")
             if context.get(k)}  # fmt: skip
    columns = [
        {k: c[k] for k in ("name", "meaning", "kind", "unit") if c.get(k)}
        for c in facts.get("dictionary") or []
    ]
    alone = [
        {"column": f["columns"][0], **{k: v for k, v in (f.get("statistics") or {}).items()
                                       if isinstance(v, int | float | str)}}
        for f in facts.get("findings") or [] if len(f.get("columns") or []) == 1
    ]  # fmt: skip
    return "\n\n".join(x for x in (
        "WHAT THE PERSON WANTS TO KNOW\n" + "\n".join(s for s in said if s),
        documents and f"THEIR DOCUMENTS\n{documents}",
        f"WHAT IS KNOWN OF THE DATA\n{json.dumps(known, ensure_ascii=False)}" if known else "",
        f"COLUMNS\n{json.dumps(columns, ensure_ascii=False)[:COLUMNS]}",
        f"NUMBERS OF SINGLE COLUMNS\n{json.dumps(alone, ensure_ascii=False)[:COLUMNS]}",
    ) if x)  # fmt: skip


async def _documents(app_state, workspace_id: UUID) -> dict[str, str]:
    """The text of the documents the study was given, by the id each is read at."""
    held = await context_engine.view(app_state, workspace_id)
    texts = {}
    for item in held.get("items") or []:
        if str(item.get("id", "")).startswith(context_engine.DOC):
            try:
                texts[item["id"]] = await context_engine.document_text(
                    app_state, workspace_id, item["id"]
                )
            except Refused:
                continue
    return texts


def _first_pages(texts: Iterable[str]) -> str:
    """The first pages of the documents that speak of the study."""
    own = list(texts)
    room = DOCUMENTS // max(1, len(own))
    return "\n\n".join(t[:room] for t in own)


def begin(context: WorkspaceContext, question: Question) -> None:
    """Start the survey of ``question`` in the background unless one runs."""
    if surveys_of(context.app_state).start(
        context.workspace_id, lambda: _survey(context, question)
    ):
        _asked(context.app_state)[run_key(context.workspace_id)] = question


def under_way(context: WorkspaceContext) -> bool:
    return surveys_of(context.app_state).running(context.workspace_id)


async def made_for(context: WorkspaceContext, question_id: str = "", again: bool = False):
    """The record and the question meant, once what is known of that question is surveyed. One
    under way for another question gives way to it: nobody would decide on what it finds."""
    running, at = surveys_of(context.app_state), context.workspace_id

    async def held() -> tuple[Any, Question | None]:
        async with study_reads(context.app_state, at) as db:
            record = await store.load(db, await db.get(Workspace, at))
        try:
            named = proposals.find(record, question_id) if question_id else None
        except ValueError as error:
            raise Refused(str(error)) from error
        return record, named or studies.asked_now(record)

    record, question = await held()
    task, reads = running.tasks.get(run_key(at)), _asked(context.app_state).get(run_key(at))
    gives_way = task and question_id and reads and not studies.same_study(reads, question)
    if gives_way:
        task.cancel()
    # one under way may be of the question as it was before: it ends, then this one is made,
    # unless a person stopped it
    if not await running.wait(at) and not gives_way:
        return record, question
    record, question = await held()
    if question is None or await wanted(context):
        return record, question
    asks, made = offered(record, question), studies.survey_of(record, question)
    may_read = asks is None or approved(record, asks)
    if may_read and (
        made is None
        or (again and (
            stands(record, question) is None or not weighed(made)
            or (made.data and made.data != studies.data_of(record))
            # a document came in since it was made
            or set(await _documents(context.app_state, at)) - set(made.documents)))
    ):  # fmt: skip
        begin(context, question)
        await running.wait(at)
        record, question = await held()
    return record, question


class RunOver(Exception):  # noqa: N818 - a reason, not an error
    """The Run the survey was begun in is finished, or another one was opened."""


async def _write(context: WorkspaceContext, actor: Actor, run_id: str | None, work) -> Any:
    async with study_writes(context.app_state, context.workspace_id) as db:
        workspace = await db.get(Workspace, context.workspace_id)
        record = await store.load(db, workspace)
        if record.run_id != run_id or record.run_ended:
            raise RunOver
        made = work(record)
        await store.flush(db, workspace, record, actor)
        return made


async def _model(context: WorkspaceContext) -> bool:
    """Whether a model is there for the survey to ask."""
    given = getattr(context.app_state, "question_survey_ask", None)
    return given is not None or (
        await model_config(context.app_state, context.workspace_id, Role.ASSISTANT) is not None
    )


async def _asker(context: WorkspaceContext) -> tuple[survey.Ask, survey.Ask | None] | None:
    """The model the survey asks, None when none is set up, and the reviewer's, which reads a
    second time what the first concluded; ``app.state.question_survey_ask`` (tests) in place of
    both."""
    given = getattr(context.app_state, "question_survey_ask", None)
    if given is not None:
        return given, None
    configs = [await model_config(context.app_state, context.workspace_id, role)
               for role in (Role.ASSISTANT, Role.CRITIC)]  # fmt: skip
    if configs[0] is None:
        return None
    turns = [uuid4().hex for config in configs if config is not None]
    async with study_writes(context.app_state, context.workspace_id) as db:
        # what each spends is a cost of the Run (``runs.metrics_of``)
        await append_record(db, context.workspace_id, kind=SURVEY_STARTED, actor_kind="agent",
                            actor_user_id=context.user_id, actor_label=str(Role.READER),
                            payload={"turn_id": turns[0], "turns": turns})  # fmt: skip

    def asker(config, turn: str) -> Asker:
        async def booked(spent: Spent) -> None:
            # spent is spent, also when the Run ended meanwhile and takes no more records
            with in_run(context.workspace_id, None):
                async with study_writes(context.app_state, context.workspace_id) as db:
                    await book_usage(db, context, {
                        "turn_id": turn, "requests": spent.requests, "role": str(Role.READER),
                        "model": config.model, "input_tokens": spent.input_tokens,
                        "output_tokens": spent.output_tokens})  # fmt: skip

        return Asker(config, booked=booked, over=budget_of(context))

    first, second = configs
    return asker(first, turns[0]), asker(second, turns[1]) if second is not None else None


async def _survey(context: WorkspaceContext, question: Question) -> None:
    try:
        await _surveyed(context, question)
    except RunOver:
        logger.info("the survey ended with its Run: nothing more of it is written")


async def _surveyed(context: WorkspaceContext, question: Question) -> None:
    from management.workspace.question.agent import fetch_fulltext

    app_state, workspace_id = context.app_state, context.workspace_id
    actor = Actor("agent", context.user_id, f"{Role.READER}:{context.model}")
    by = f"agent:{Role.READER}"
    async with study_reads(app_state, workspace_id) as db:
        record = await store.load(db, await db.get(Workspace, workspace_id))
    run_id = record.run_id
    ask = None if record.run_ended else await _asker(context)
    if ask is None:
        return
    ask, second = ask
    texts = await _documents(app_state, workspace_id)
    try:
        own = await survey.own_papers(ask, texts)
    except Exception:  # noqa: BLE001 - they still speak of the study, as before
        logger.warning("the documents of the study were not sorted", exc_info=True)
        own = []
    # a paper speaks of its own study, not of this one
    papers = {url for p in own for url in p.oa_urls}
    told = about(record, question, _first_pages(t for i, t in texts.items() if i not in papers))
    began, data = {s.id for s in record.items(Survey)}, studies.data_of(record)
    matters = size(known_of(record), families.outcomes(question.targets))
    literature = await literature_of(app_state, workspace_id)
    where: dict[str, Any] = {"sources": literature.sources, "year_min": literature.year_min,
                             "web": literature.web}  # fmt: skip
    logged: list[int] = [0]
    ids: dict[str, str] = {}
    held, mine = _found(app_state), (*run_key(workspace_id), normal(question.text))
    found, admitted = None, None
    if policy_of(record) == "propose_first":
        if (proposal := offered(record, question)) is None:
            terms = await survey.terms_of(ask, told)
            found = await survey.search(ask, literature.port, terms, **where)
            held[mine] = found
            if not (wish := await survey.pick(ask, found, survey.OPENED)):
                return  # nothing to approve: it is searched again when asked for again
            await _write(
                context, actor, run_id, lambda record: _offer(record, question, found, wish)
            )
            return
        found, admitted = held.pop(mine, None), approved(record, proposal)
        if found is None:  # this process did not make the search: the papers approved are enough
            found = _of_the_record(record, proposal, admitted, await survey.terms_of(ask, told))

    def log(record, found: survey.Found) -> None:
        """The searches not on the record yet; of papers approved one by one the approval is."""
        if studies.protocol(record) is None:
            studies.write_protocol(record, include=[], by=by, staged=True,
                                   queries=found.terms.queries)  # fmt: skip
        new = [r for r in found.reports[logged[0] :] if admitted is None or r[0] == survey.OWN]
        if new:
            ids.update(survey_record.log_searches(
                record, new, by=by,
                filters={"limit": survey.PER_QUERY, "year_min": literature.year_min,
                         "sources": list(literature.sources)}))  # fmt: skip

    async def searched(found: survey.Found) -> None:
        await _write(context, actor, run_id, lambda record: log(record, found))
        logged[0] = len(found.reports)

    fetch = getattr(app_state, "question_fulltext", None) or fetch_fulltext

    async def opened(url: str) -> str | None:
        return texts[url] if url in texts else await fetch(url)

    out = await survey.run(
        ask, literature.port, opened, told, **where, language=LANGUAGE, searched=searched,
        found=found, admitted=admitted, second=second, own=own,
    )  # fmt: skip

    def conclude(record) -> None:
        # another process may have surveyed the same question meanwhile: one of the two stands
        if any(s.id not in began and studies.speaks_for(s, question)
               for s in record.items(Survey)):  # fmt: skip
            return
        log(record, out.found)
        nearest = next((r for r in out.rows if out.weighed and r.key == out.weighed.closest), None)
        kept, missed = survey_record.note_reads(record, out.reads, ids, by=by, closest=nearest)
        survey_record.conclude(
            record, out, asked=question.text, of=question, findings=kept, missed=missed, by=by,
            web_searches=sum(getattr(getattr(a, "spent", None), "searches", 0)
                             for a in (ask, second)),
            mattered=matters.value if matters else None, data=data, documents=list(texts),
        )  # fmt: skip

    await _write(context, actor, run_id, conclude)


def _found(app_state) -> dict[tuple[UUID, str | None, str], survey.Found]:
    """The searches whose papers wait to be approved, by the Run and the question they were made
    for (``offered``), so the reading goes on from them."""
    held = getattr(app_state, "question_surveys_found", None)
    if held is None:
        held = app_state.question_surveys_found = {}
    return held


def _offer(record, question: Question, found: survey.Found, wish: list[str]) -> None:
    """Ask for the papers the survey would read, in place of putting what it found on the record."""
    reports = [report for _, report in found.reports]
    record.append(ProposedSources(
        queries=found.terms.queries, found=len(found.papers),
        records=[cards.found_paper(found.papers[i]) for i in wish],
        errors=[e for r in reports for e in r.errors],
        sources=sorted({s for r in reports for s in r.per_source}),
        trace={"survey_of": normal(question.text),
               "purpose": f"The papers a survey of what is known would read for: {question.text}"},
    ))  # fmt: skip


def _paper(p) -> Paper:
    """A found paper of the record as the survey reads it."""
    return Paper(paper_id=p.id, title=p.title, year=p.year or 0, abstract=p.abstract, doi=p.doi,
                 pub_type=p.pub_type, oa_urls=tuple(p.open_at), is_retracted=p.retracted,
                 source_records=tuple(SourceRecord(s, p.id) for s in p.providers))  # fmt: skip


def _of_the_record(record, proposal, admitted: set[str], terms: survey.Terms) -> survey.Found:
    papers = [_paper(p) for p in proposal.records if p.id in admitted]
    return survey.Found(terms, papers={p.paper_id: p for p in papers})


async def wanted(context: WorkspaceContext) -> str:
    """Why no survey starts here; empty when one may."""
    async with study_reads(context.app_state, context.workspace_id) as db:
        record = await store.load(db, await db.get(Workspace, context.workspace_id))
    if policy_of(record) == "selected_only":
        return "this Run reads only the sources its researcher selected: read those"
    if not await _model(context):
        return "no model is set up for it"
    if studies.asked_now(record) is None:
        return "no question is open yet: propose one, then survey it"
    return ""


async def question_proposed(app_state, workspace: Workspace, user_id: UUID) -> None:
    """A question a person proposed outside a turn starts the survey as one of the assistant's."""
    config = await model_config(app_state, workspace.id, Role.ASSISTANT)
    await question_opened(WorkspaceContext(
        app_state=app_state, workspace_id=workspace.id, study_id=workspace.project_id,
        user_id=user_id, kind=workspace.kind, role=str(Role.ASSISTANT),
        model=config.model if config else "none"))  # fmt: skip


async def question_opened(context: WorkspaceContext) -> None:
    """A question was opened: the survey of the study starts, once."""
    if context.role != str(Role.ASSISTANT) or await wanted(context):
        return
    async with study_reads(context.app_state, context.workspace_id) as db:
        record = await store.load(db, await db.get(Workspace, context.workspace_id))
    question = studies.asked_now(record)
    if studies.survey_of(record) is None and offered(record, question) is None:
        begin(context, question)


def told_of(record, question: Question, made: Survey, code: str) -> dict[str, Any]:
    """The survey as the assistant reads it, each statement with the ids it rests on."""
    papers = studies.found(record)
    cards = {c.id: c for c in studies.current_cards(record) if c.included}
    said = {}
    for f in record.items(EvidenceFinding):
        if f.card in cards:
            card = cards[f.card]
            paper = papers.get(card.paper)
            said.setdefault(f.card, {
                "card": f.card, "study": frame(card.title, code),
                "year": paper.year if paper else None, "read": f.evidence_depth, "findings": [],
            })["findings"].append({
                "id": f.id, "claim": f.claim, "effect": f.effect, "design": f.study_design,
                "answers": f.answers})  # fmt: skip
    return {
        "survey": made.id, "for": made.asked, "names_other_fields_use": made.names,
        "counts": made.counts, "closest": made.closest, "settled": made.settled,
        "unsettled": made.unsettled,
        # of the studies that still count
        "expected_size": studies.expected(record, question) or {
            "unit": made.unit, "trust": "none", "why": made.trust_why, "from": [],
            "left_out": made.left_out},
        "left_open": [o.model_dump() for o in made.openings if o.gap],
        "already_answered": [
            {"idea": o.first, "why": o.why, "by": o.against}
            for o in made.openings if o.status == "answered"
        ],
        "given_up_or_unfinished": [
            {"idea": o.first, "why": o.why}
            for o in made.openings if o.status in ("dropped", "unfinished")
        ],
        "studies": list(said.values()),
        "limits": made.limits,
        # the person may hold one: added to this question's documents, it is read on ``again``
        "nobody_could_open": made.closed,
    }  # fmt: skip


def toolkit(context: WorkspaceContext) -> list[ToolSpec]:
    code = nonce_for(None, str(context.workspace_id))

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Survey what is known",
          current=True)  # fmt: skip
    async def question_survey(question_id: str = "", again: bool = False) -> Result:
        """What earlier work says of the study's question. The platform reads it for you: it
        searches the scholarly indexes and the web under the names other fields use, opens the
        nearest papers and trade reports and reads up to sixty in all, the others by their abstract
        (``read`` says which), checks each quote, puts the sizes they found in this outcome's own
        unit, and tries to answer what they seem to leave open. It began when you opened the first
        question; this waits for what is left of it, some minutes, and returns it.
        Everything it kept is on the record already: cite its ids, note nothing twice.
        ``question_id``: where several are open, the one whose answer the researcher would decide
        on, which you mean to recommend: it is the one read for.
        ``again``: once the question asks something else than ``for`` says, survey the new one;
        also when its limits say the evidence was not weighed, when the data changed since, or once
        the researcher added a paper of ``nobody_could_open`` to this question's documents (tell
        them which would matter most, once). In a Run whose researcher approves
        papers first it returns the papers it would read: ask for them
        (question_approve_sources), then call this again.
        Read further yourself only where a paper named here must be checked at its words."""
        if why := await wanted(context):
            raise Refused(why)
        record, question = await made_for(context, question_id, again)
        made, asks = studies.survey_of(record, question), offered(record, question)
        if asks is not None and not approved(record, asks):
            return Result({
                "status": "awaiting_approval", "proposal": asks.id, "found": asks.found,
                "papers": [{"id": p.id, "title": frame(p.title, code), "year": p.year}
                           for p in asks.records],
                "next": "ask with question_approve_sources, then call question_survey again",
            })  # fmt: skip
        if made is None:
            raise Refused(
                "the survey did not end: search and read yourself (question_search_literature, "
                "question_read_papers), and say in the limits that the review is a narrow one. "
                + IDEAS
            )
        return Result({**told_of(record, question, made, code), "next": IDEAS})

    return [question_survey]
