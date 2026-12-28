"""Collect the human decisions that Experimental Design cannot make."""

from __future__ import annotations

import json
import math
import re
from inspect import cleandoc
from typing import Annotated, Literal
from uuid import UUID

from logos_agent import Option, Refused, Result, ToolSpec, tool
from logos_agent.questions import EASY, Context, Pick, Picture
from logos_design.brief import label as field_label
from logos_design.critique import PROMISE, checklist, text_hash
from logos_design.parts import received
from pydantic import Field
from sqlalchemy import select

from management.workspace import ask, objects, phases
from management.workspace.continuity import ANSWERED, deliver
from management.workspace.design import decision, service
from management.workspace.design.agent import DECIDED
from management.workspace.models import AgentSession, StudyRecord, Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes

STOP = "design.researcher_answered"
REQUEST = "design.request"
LIMIT = "design.request_limited"
STOPS = frozenset({"sesoi", "level", "lock"})


#: an amount that could be misread: a share, a range or a minus, a thousands sign, a multiple
UNCLEAR = re.compile(
    r"%|percent|-\s*\d|[1-9]\d{0,2}[.,]\d{3}\b|\d\s*(k|m|b)\b|"
    r"thousand|million|billion|no more than|at most|less than|below|under|"
    r"[^\W\d_a-zA-Z]",  # a word of another language may scale it: ask
    re.IGNORECASE,
)
#: the researcher does not know the amount, in their own words
NOT_KNOWN = re.compile(
    r"\bunknown\b|don'?t know|do not know|not sure|no idea",
    re.IGNORECASE,
)


#: how much of a request the other Workspace reads
REQUEST_CHARS = 2000
#: they leave the amount to the assistant, in their own words
LEFT_TO_YOU = re.compile(
    r"\bdelegate|you (decide|choose)|up to you",
    re.IGNORECASE,
)


NO_SIZE = {"sesoi": None, "sesoi_unknown": True, "sesoi_basis": None, "sesoi_source": None}


def _margin(text):
    """Read a value from the researcher's answer, and its source: their own word when they give
    the amount alone."""
    try:
        given = json.loads(text)
    except ValueError:
        given = None
    if isinstance(given, dict):
        value, source = given.get("sesoi"), str(given.get("source") or "").strip()
    else:
        # "0.05: 5 points" or "250 - the cost of a video"; a number after a dash is a range
        found = re.fullmatch(
            r"\s*(\d+(?:[.,]\d+)?)\s*(?::\s*(?=\S)|[-—–]\s*(?=[^\d\s]))(.+)", text, re.DOTALL
        )
        value, source = (
            (float(found[1].replace(",", ".")), found[2].strip()) if found else (None, "")
        )
        # an amount alone ("250 USD"): one number, no share or thousands sign to misread
        alone = re.fullmatch(r"\D*?(\d+(?:[.,]\d+)?)\D*", text)
        unclear = UNCLEAR.search(text) or NOT_KNOWN.search(text)
        if value is None and alone and not unclear:
            value = float(alone[1].replace(",", "."))
            source = f"the researcher's own answer: {text.strip()}"
    if (
        not isinstance(value, (float, int))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0
        or not source
    ):
        return None
    return {
        "sesoi": value,
        "sesoi_basis": "practical",
        "sesoi_source": source,
        "sesoi_unknown": False,
    }


async def accept_change(db, workspace, subject: str, user_id, answer: str, fields=()) -> bool:
    """What the researcher chose or approved (``fields``, just now, or earlier in this plan) is
    their acceptance of that change to the question: a live study asked for it three times. Only
    when nothing else of the question changed with it; says whether it settled the point."""
    design = await service.design_of(db, workspace.id, subject)
    made = service.filled(design) if design is not None else None
    if made is None:
        return False
    p = made.protocol
    theirs = {*fields, *design.accepted}
    if design.level_by == "researcher":
        theirs.add("level")
    settled = {kind for field, kind in decision.MEANING.items() if field in theirs}
    changed = [
        x for x in received(p.question, p.decisions, p.rivals, p.level) if x.state == "changed"
    ]
    item = next((i for i in checklist(p) if i.id == PROMISE), None)
    if item is None or any(x.kind not in settled for x in changed):
        return False
    await settle_change(db, workspace.id, subject, user_id, item, answer)
    return True


async def settle_change(db, workspace_id, subject: str, user_id, item, answer: str) -> None:
    """The researcher accepts what the plan changed of their question, as ``item`` says it now."""
    await append_record(
        db, workspace_id, kind="design.critique_answered",
        payload={"summary": "The researcher accepted a change of the question.",
                 "item_id": PROMISE, "resolution": "limit",
                 "reason": f"The researcher chose: {answer}"[:1200],
                 "text_sha256": text_hash(item.text)},
        actor_kind="user", actor_user_id=user_id, object_id=subject, object_kind=service.KIND,
    )  # fmt: skip


async def pending_requests(db, workspace_id):
    """List Design's outgoing requests not done and not carried as an accepted limitation."""
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.kind.in_((REQUEST, LIMIT, "request.decided", ANSWERED)),
        )
        .order_by(StudyRecord.seq)
    )
    pending = {}
    for event in rows:
        if event.kind == REQUEST:
            pending[event.payload["request_id"]] = event.payload["what"]
        elif event.kind == LIMIT or (event.kind == ANSWERED and event.payload["done"]):
            pending.pop(event.payload["request_id"], None)
        elif event.kind == ANSWERED:
            continue  # not done: what is missing is still to carry, or to plan around
        else:
            for ref in event.refs:
                pending.pop(ref["id"], None)
    return pending


def _level(text: str, *, chosen: bool) -> str | None:
    """The level an answer names. A chosen option says it in plain words ("Exploration on the
    rows already read"); the researcher's own words are not searched: they may name what they do
    not want."""
    said = text.strip().lower()
    named = [w for w in ("exploration", "confirmation") if said == w or (chosen and w in said)]
    return named[0] if len(named) == 1 else None


#: how a stop is read: the values an answer to it can have
READS = {
    "level": ("exploration", "confirmation"),
    "sesoi": ("amount", "unknown", "delegated"),
}
#: what the assistant does with an amount the researcher leaves to it
PROPOSE = (
    "Not knowing is an answer: propose an amount yourself with design_propose_sesoi, with your "
    "reason in why_text. The plan shows it as your choice, and they can change it there. Do not "
    "ask again."
)


class Choice(Option):
    """An option of a stop, in the researcher's own language, with what choosing it means.
    ``reads_as``: at level, exploration or confirmation; at sesoi, amount (with ``amount``, in the
    outcome's own unit, a share as 0.05), unknown or delegated."""

    reads_as: Literal["exploration", "confirmation", "amount", "unknown", "delegated"] | None = None
    amount: float | None = None


def _read(stop: str, reads_as: str | None, amount: float | None, text: str) -> dict | None:
    """The decision a reading of the researcher's words gives, their exact words kept beside it
    as its source; empty when they leave it to the assistant, None when it is no reading of this
    stop."""
    if reads_as not in READS.get(stop, ()):
        return None
    if stop == "level":
        return {"level": reads_as}
    if reads_as != "amount":
        return dict(NO_SIZE) if reads_as == "unknown" else {}
    if amount is None or not math.isfinite(amount) or amount <= 0:
        return None
    return {"sesoi": amount, "sesoi_basis": "practical", "sesoi_unknown": False,
            "sesoi_source": f"the researcher's own answer: {text.strip()}"}  # fmt: skip


def _names(text: str, amount: float) -> bool:
    """Whether the researcher's words hold this number, as written or as percentage points."""
    said = [float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", text)]
    return any(math.isclose(amount, x) or math.isclose(amount, x / 100) for x in said)


def _amount(text: str) -> bool:
    """Whether an option at the smallest difference can be read once chosen."""
    if _margin(text) is not None:
        return True
    return not re.search(r"\d", text) and bool(LEFT_TO_YOU.search(text) or NOT_KNOWN.search(text))


def toolkit(context, load, may_change) -> list[ToolSpec]:
    """Ask for a level, a SESOI or a lock and record approved requests upstream."""
    hooks = ask.AskPlan(sources=("design_read", "read_input"))
    label = f"{context.role}:{context.model}"

    async def _stop(db, subject, stop):
        found = await db.scalar(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == context.workspace_id,
                StudyRecord.object_id == subject,
                StudyRecord.kind == STOP,
                StudyRecord.payload["stop"].as_string() == stop,
            )
            .order_by(StudyRecord.seq.desc())
            .limit(1)
        )
        return None if found is None else {**found.payload, "seq": found.seq}

    async def _answered(db, design, subject, stop):
        """The researcher's answer that still stands: one on the lock is about the plan they saw,
        so they are asked again once it moved on."""
        given = await _stop(db, subject, stop)
        moved = given and stop == "lock" and design.revision > given["seq"]
        return None if moved else given

    async def _refusal(arguments):
        """Why a stop is not fit to ask now."""
        stop, subject = arguments.get("stop"), arguments.get("subject")
        if not stop:
            return None  # an ordinary question: the shared contract alone reads it
        if stop not in STOPS:
            return f"stop is one of {', '.join(sorted(STOPS))}, or left out."
        given = [
            o if isinstance(o, dict) else o.model_dump() for o in arguments.get("options") or []
        ]
        labels = [
            str(o.get("label"))
            for o in given
            if _read(stop, o.get("reads_as"), o.get("amount"), str(o.get("label"))) is None
        ]
        if stop == "level" and any(_level(text, chosen=True) is None for text in labels):
            return (
                "Give each option at level its reads_as, exploration or confirmation; its label "
                "stays in the researcher's language."
            )
        if stop == "sesoi" and (unread := [text for text in labels if not _amount(text)]):
            return (
                f"Say what choosing {'; '.join(unread)} means: reads_as amount with amount, the "
                "number in the outcome's own unit (a share as 0.05), or unknown, or delegated. "
                "The label stays in the researcher's language."
            )
        async with study_reads(context.app_state, context.workspace_id) as db:
            try:
                workspace, design = await load(db, subject)
                await may_change(db, workspace, design)
            except Refused as error:
                return str(error)
            if current := await _answered(db, design, subject, stop):
                return f"The researcher already answered {stop}: {current['answer']}."
        if stop == "lock":
            actor = Actor("agent", context.user_id, label)
            progress = await phases.progress(context.app_state, workspace, actor)
            final = next(row for row in progress["phases"] if row["key"] == "lock")
            # an independent review and no broken rule; anything else open is told in the question
            required = {"critiqued", "no_blocker"}
            left = [c for c in final["exit"] if c["key"] in required and not c["met"]]
            if left:
                return "Before the lock, still to do: " + "; ".join(
                    f"{c['text']} ({c['why']})" for c in left
                )
        return None

    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Ask the researcher",
        asks=ask.asks_for(context.app_state, context.workspace_id, hooks), refuses=_refusal,
    )  # fmt: skip
    async def ask_researcher(
        question: str,
        kind: Annotated[str, Field(json_schema_extra={"enum": ["value", "fact"]})],
        context: Context,
        options: list[Choice],
        explanation: str,
        stop: Annotated[
            str | None, Field(json_schema_extra={"enum": ["level", "lock", "sesoi", None]})
        ] = None,
        subject: str | None = None,
        detail: str | None = None,
        picture: Picture | None = None,
        pick: Pick = "one",
        settles: str | None = None,
    ) -> Result:
        """Ask the researcher anything only they can answer, at any time: kind=fact for what they
        know of the data and its making (was this score taken before the ward decided?),
        kind=value for a choice of theirs. Their answer is recorded; act on it: how the groups
        came about goes in ``assignment``, what is known of a column's time in ``variables``.

        Give ``stop`` with ``subject`` (a design ID) only for the three answers the plan keeps by
        themselves: sesoi, level and lock, with kind=value.
        Write the options in the researcher's language and give each its ``reads_as`` (level:
        exploration, confirmation; sesoi: amount with ``amount`` in the outcome's own unit,
        unknown, delegated). For sesoi use pick amount with likely values, asking
        what acting on the answer costs them
        (never beside the effect the data show); not knowing is an answer too. Words of their own
        are yours to read: record them with design_record_answer. Ask
        at lock only about a choice of theirs that would change the plan, never whether they
        want to read or lock it: the Design screen asks that. One thing in one question; ask only
        what would change the plan, and write what the brief leaves unsaid and the researcher may
        not know (a unit, how a clock is read) as a limitation without asking. Never ask whether to
        wait, or to keep the draft unlocked: that needs no answer, so go on with what you can do. A
        lock answer sends the researcher to their approval route. When you ask again, in new
        words, a question they put off, give its old words as ``settles``."""
        # a stop not fit to ask was never put to the researcher: the agent reads why, not silence
        asked_for = {"stop": stop, "subject": subject, "kind": kind, "options": options}
        if reason := await _refusal(asked_for):
            raise Refused(reason)
        asked = ask.Asked(
            question,
            kind,
            context,
            options,
            explanation,
            detail=detail,
            settles=settles,
            picture=picture,
            pick=pick,
        )
        given = await ask.ask(workspace_context, hooks, asked)
        if not stop or given.response not in ("choose", "answer"):
            return Result(given.data, words=given.words)
        answer = given.text.strip()
        values, reads_as = {} if stop == "lock" else None, None
        if stop != "lock":
            chosen = next((o for o in options if o.label.strip() == answer), None)
            if given.response == "choose" and chosen is not None:
                reads_as = chosen.reads_as
                values = _read(stop, reads_as, chosen.amount, answer)
            if values is None and stop == "level":
                level = _level(answer, chosen=given.response == "choose")
                values = {"level": level} if level else None
            elif values is None and not re.search(r"\d", answer) and LEFT_TO_YOU.search(answer):
                values, reads_as = {}, "delegated"
            elif values is None and not re.search(r"\d", answer) and NOT_KNOWN.search(answer):
                values, reads_as = dict(NO_SIZE), "unknown"
            elif values is None:
                values = _margin(answer)
            if values is None:  # words code cannot read, in any language: the assistant reads them
                given.data["next"] = (
                    "Read their words yourself and record the reading with design_record_answer; "
                    "their words are kept beside it. Do not ask again."
                )
                return Result(given.data, words=[*given.words, given.data["next"]])
        await _keep(subject, stop, answer, values, reads_as)
        if stop == "lock":
            given.data["next"] = "The researcher submits and locks in the Design screen."
        elif reads_as in ("unknown", "delegated"):
            given.data["next"] = PROPOSE
        return Result(given.data, words=[*given.words, *map(str, given.data.values())])

    workspace_context = context

    async def _keep(
        subject: str, stop: str, answer: str, values: dict, reads_as: str | None,
        *, theirs: bool = True,
    ) -> None:  # fmt: skip
        """The researcher's words and what they decide. ``theirs``: whether the value is in their
        words; one the assistant put there is recorded as its own choice."""
        user = workspace_context.user_id
        async with study_writes(workspace_context.app_state, workspace_context.workspace_id) as db:
            workspace, design = await load(db, subject, for_update=True)
            await may_change(db, workspace, design)
            if await _answered(db, design, subject, stop):
                raise Refused(f"The researcher already answered {stop}.")
            await append_record(
                db, workspace.id, kind=STOP,
                payload={"stop": stop, "answer": answer,
                         **({"reads_as": reads_as} if reads_as else {}),
                         "summary": f"The researcher answered: {field_label(stop)}."},
                actor_kind="user", actor_user_id=user, object_id=subject,
                object_kind=service.KIND,
            )  # fmt: skip
            if not values:
                return
            proposed = decision.changed(design, values)
            whose = {"actor_kind": "user"} if theirs else {
                "actor_kind": "agent", "actor_label": label
            }  # fmt: skip
            await append_record(
                db, workspace.id, kind=DECIDED,
                payload={"decisions": proposed.decisions.model_dump(mode="json"),
                         "accepted": design.accepted, "field": stop,
                         **({} if theirs else {"set_by": "agent", "approved_by": None,
                                               "why": f"My reading of your answer: {answer}"}),
                         "summary": f"The researcher's decision: {field_label(stop)}."
                         if theirs else f"The assistant read an answer: {field_label(stop)}."},
                actor_user_id=user, object_id=subject, object_kind=service.KIND, **whose,
            )  # fmt: skip
            if theirs:
                await accept_change(db, workspace, subject, user, answer, {stop})

    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Record your answer",
        words=["recorded", "next"],
    )  # fmt: skip
    async def design_record_answer(
        question: str,
        stop: Annotated[str, Field(json_schema_extra={"enum": ["level", "sesoi"]})],
        subject: str,
        reads_as: Annotated[
            str,
            Field(json_schema_extra={
                "enum": ["exploration", "confirmation", "amount", "unknown", "delegated"]
            }),
        ],
        amount: float | None = None,
    ) -> Result:  # fmt: skip
        """Record what the researcher's own words mean, whatever their language, when they
        answered your ``question`` (its text as you asked it) at stop level or sesoi. Their exact
        words are kept beside your reading. ``reads_as``: level: exploration or confirmation;
        sesoi: amount, with ``amount`` the number they gave in the outcome's own unit (5
        percentage points of a share is 0.05), unknown when they do not know, delegated when they
        leave it to you. Never turn "I don't know" into an amount here."""
        given = await ask.own_words(context.app_state, context.workspace_id, question)
        if given is None:
            raise Refused("The researcher has not answered this question in their own words.")
        words = given[0]
        values = _read(stop, reads_as, amount, words)
        if values is None:
            raise Refused(f"At {stop}, reads_as is one of {', '.join(READS.get(stop, READS))}; an "
                          "amount comes with its number above 0.")  # fmt: skip
        theirs = reads_as != "amount" or _names(words, float(amount or 0))
        await _keep(subject, stop, words, values, reads_as, theirs=theirs)
        told = {"recorded": reads_as}
        if reads_as in ("unknown", "delegated"):
            told["next"] = PROPOSE
        return Result(told, words=[*told.values()])

    async def _size_waits(arguments) -> bool:
        """Whether the size waits for the researcher: another one than the question set."""
        given = {"sesoi": arguments.get("value"), "source": arguments.get("why_text")}
        values = _margin(json.dumps(given))
        if values is None:
            return False  # the tool refuses it
        try:
            async with study_reads(context.app_state, context.workspace_id) as db:
                _, design = await load(db, str(arguments.get("design_id")))
                after = decision.changed(design, values)
                return decision.asks_another(design, after) and not await decision.declined(
                    db, context.workspace_id, decision.card(design, after, "")
                )
        except Refused:
            return False

    async def _size_preview(design_id: str, value: float, why_text: str = "") -> Result:
        values = _margin(json.dumps({"sesoi": value, "source": why_text or "not said"}))
        if values is None:
            raise Refused("Give a positive margin and the reason for it.")
        async with study_reads(context.app_state, context.workspace_id) as db:
            _, design = await load(db, design_id)
        made = decision.card(design, decision.changed(design, values), why_text)
        return Result({"card": made}, words=["card", *decision.card_words(made)])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        title="Set the smallest difference that matters",
        waits=_size_waits,
        preview=_size_preview,
    )
    async def design_propose_sesoi(design_id: str, value: float, why_text: str) -> Result:
        """Set the SESOI with its source and the reason it matters. The size the question set, or
        one where it set none, is recorded as your choice; another size waits for the
        researcher."""
        values = _margin(json.dumps({"sesoi": value, "source": why_text}))
        if values is None:
            raise Refused("Give a positive margin and the reason for it.")
        async with study_writes(context.app_state, context.workspace_id) as db:
            ws, design = await load(db, design_id, for_update=True)
            await may_change(db, ws, design)
            if design.decisions is not None and design.decisions.sesoi_basis:
                values["sesoi_basis"] = design.decisions.sesoi_basis
            proposal = decision.changed(design, values)
            approved = await decision.approver(db, context, design, proposal, why_text)
            await append_record(
                db, ws.id, kind=DECIDED,
                payload={"decisions": proposal.decisions.model_dump(mode="json"),
                         "accepted": design.accepted, "field": "sesoi", "summary": why_text[:400],
                         "why": why_text[:2000], "delegated": approved is None,
                         "set_by": "agent", "approved_by": approved},
                actor_kind="agent", actor_user_id=context.user_id, actor_label=label,
                object_id=design_id, object_kind=service.KIND,
            )  # fmt: skip
            if approved is not None:
                await accept_change(db, ws, design_id, context.user_id, why_text, {"sesoi"})
        said = {"set": "sesoi"}
        size = next((r for r in received(design.question, proposal.decisions, [])
                     if r.kind == "size" and r.state == "changed"), None)  # fmt: skip
        if size is not None and approved is None:
            said["note"] = (
                f"The question set {size.asked} and the plan now uses {size.plan}: another size "
                f"answers another question. Set {size.asked} again, or tell the researcher why "
                "it changed."
            )
        return Result(said, words=[*said, *said.values()])

    def _bad_request(arguments) -> str | None:
        """A request that cannot be sent is refused before the researcher is asked about it."""
        given = [str(arguments.get(k) or "").strip() for k in ("what", "why_text")]
        if arguments.get("to") in ("question", "data") and all(given):
            return None
        return 'to is "question" or "data", with what is asked and why_text'

    @tool(
        reads_outcome=False, changes_data=False, decision=True, title="Ask the {to} step for more",
        refuses=_bad_request, waits=lambda _arguments: False,
    )  # fmt: skip
    async def design_request(
        to: Annotated[str, Field(json_schema_extra={"enum": ["question", "data"]})],
        what: str,
        why_text: str,
        refs: list[str],
    ) -> Result:
        """Ask the pinned Question or Data Workspace for evidence the design needs. It is sent at
        once and the researcher is told: a request changes nothing they chose. The answer reaches
        you by itself, so go on meanwhile with what does not depend on it; a question already
        sent needs no second request. What came back earlier is under "Your requests" in your
        instructions: what it could not establish stays unknown. A note, or what the
        researcher told you, belongs in the plan and its limitations, not in a request.
        What nobody can establish is a limitation (``design_limit_request``) and does not hold
        the plan back."""
        if to not in ("question", "data") or not (what.strip() and why_text.strip()):
            raise Refused(_bad_request({"to": to, "what": what, "why_text": why_text}) or "")
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            designs = await service.designs_of(db, workspace.id)
            if not designs:
                raise Refused(
                    "There is no draft yet: create one with design_create first. Its accepted "
                    "Question and Data become the ones a request goes to."
                )
            targets = set()
            for d in designs:
                if to == "data":
                    targets.add(UUID(d.data_workspace_id))
                elif d.handoff:
                    qref = d.handoff["question"]
                    pinned = await objects.creation(
                        db, workspace.project_id, qref["id"], qref["version"]
                    )
                    if pinned is not None:
                        targets.add(pinned.workspace_id)
            if to == "question" and not targets:
                raise Refused(
                    "The question was typed in by hand: no Question Workspace stands behind it. "
                    "Ask the researcher about the question itself. How the comparison is computed "
                    "is set by this plan's decisions, and no other Workspace has to build it."
                )
            if len(targets) != 1:
                raise Refused(
                    "The design family needs one pinned source for this request: create a draft "
                    "with design_create first (its accepted Question and Data become the "
                    "sources), or, when drafts read different sources, ask the researcher to "
                    "accept a link from the one to ask."
                )
            target = await db.get(Workspace, targets.pop())
            if target is None or target.project_id != workspace.project_id or target.kind != to:
                raise Refused("The pinned source is unavailable.")
            made = await objects.create_request(
                db, workspace, target, kind="data_request" if to == "data" else "scope_change",
                message=what.strip()[:REQUEST_CHARS], based_on=[], actor_user_id=context.user_id,
                extra={"why": why_text.strip()[:2000], "evidence": list(dict.fromkeys(refs))},
                by_agent=label,
            )  # fmt: skip
            await append_record(
                db, workspace.id, kind=REQUEST,
                payload={"request_id": made.object_id, "to": to,
                         "what": what.strip()[:REQUEST_CHARS],
                         "summary": f"Asked the {to} step for more."},
                actor_kind="agent", actor_user_id=context.user_id, actor_label=label,
            )  # fmt: skip
            waiting = await pending_requests(db, workspace.id)
            held = await db.scalar(
                select(AgentSession.id).where(
                    AgentSession.workspace_id == target.id,
                    AgentSession.status == "waiting_approval",
                ).limit(1)
            )  # fmt: skip
        deliver(context.app_state, target.id)
        # its own words sent back: it asked one thing five times when it saw only an id
        said = {"requested": made.object_id, "not_answered_yet": waiting}
        if held is not None:
            said["held"] = (
                f"The {to} Workspace waits for the researcher's own answer to a question it asked, "
                "and reads this after it. Tell the researcher, and go on meanwhile."
            )
        told = [*waiting, *waiting.values()]
        return Result(said, words=[*said, made.object_id, *told])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Record a limitation of what was asked",
    )
    async def design_limit_request(request_id: str, why_text: str) -> Result:
        """Carry an unanswered request forward as a limitation. It is told to the researcher and
        read before the lock; it changes nothing of the plan."""
        if len(why_text.strip()) < 20:
            raise Refused("Explain what evidence is missing and what it limits.")
        async with study_writes(context.app_state, context.workspace_id) as db:
            if request_id not in await pending_requests(db, context.workspace_id):
                raise Refused("No pending Design request with that ID.")
            await append_record(
                db, context.workspace_id, kind=LIMIT,
                payload={"request_id": request_id, "summary": why_text.strip()[:2000]},
                actor_kind="agent", actor_user_id=context.user_id, actor_label=label,
            )  # fmt: skip
        return Result({"limited": request_id}, words=["limited", request_id])

    ask_researcher.fn.__doc__ = f"{cleandoc(ask_researcher.fn.__doc__ or '')}{EASY}"
    return [
        ask_researcher,
        design_record_answer,
        design_propose_sesoi,
        design_request,
        design_limit_request,
    ]
