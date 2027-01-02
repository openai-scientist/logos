"""Read-only tools over the project views the Platform sent with the run, the earlier answers of
the researcher they hold, and the event that tells the Platform what an answer settled.

The views are one frozen input file (``PROJECT_VIEWS``), so a replay reads the same copy. The
tools change nothing and pass no action pipeline. They answer from the file alone: a record holds
no estimate, interval or p value, and a verdict word only when the record is from another dataset
snapshot than this run's (the Platform decided that when it wrote the file)."""

import json
from collections.abc import Sequence
from typing import Any, Literal

from logos_contract.artifacts import (
    ANSWER_KEPT,
    PROJECT_VIEWS,
    REQUEST_RAISED,
    REQUEST_SETTLED,
    EarlierAnswer,
    KeptAnswer,
    ProjectRequest,
    ProjectViews,
    RequestSettlement,
    SettledPremise,
)
from logos_contract.artifacts.project import RequestKind, RequestTarget
from logos_contract.handoff_decisions import COLUMN_TIME, TIME_TIERS, Decision
from pydantic import BaseModel, Field, ValidationError

from ..agent import Tool
from ..answering import OptionSets
from ..context import Answer, RunContext
from ..narrate import narrate

PROJECT_TOOL_NAMES = (
    "project_brief",
    "project_records",
    "project_request",
    "project_request_settle",
)
_SHORT = 8
#: How the Platform ends a question it cut to keep it short.
_CUT = "..."
#: Records one call of ``project_records`` returns at most.
PAGE = 20

NO_VIEWS = {"available": False, "note": "this run has no project views: nothing is known yet"}


class _NoArgs(BaseModel):
    pass


class RecordsArgs(BaseModel):
    claim_key: str | None = Field(default=None, description="Only records of this claim key.")
    hypothesis_id: str | None = Field(default=None, description="Only records of this hypothesis.")
    snapshot_sha256: str | None = Field(
        default=None, description="Only records made on this dataset snapshot."
    )
    offset: int = Field(default=0, ge=0, description="Records to skip, for the next page.")


def current_views(ctx: RunContext) -> ProjectViews | None:
    """The project as the Platform holds it now, so a stage reads what other scopes have recorded
    since this run started; the frozen copy when the Platform cannot be reached. The tool result
    is journaled, so a replay reads the same answer."""
    return ctx.project_view_blocking() or load_views(ctx)


def load_views(ctx: RunContext) -> ProjectViews | None:
    """The views of this run, or None when it has none or the file cannot be read."""
    file = ctx.input(PROJECT_VIEWS)
    if file is None:
        return None
    try:
        return ProjectViews.model_validate(json.loads(file.path.read_bytes()))
    except (OSError, ValueError, ValidationError):
        return None


def earlier_answers_of(ctx: RunContext, topic: str) -> dict[str, EarlierAnswer]:
    """The researcher's newest earlier answer of ``topic`` on this run's dataset file, by what it
    was about; empty without views."""
    views = load_views(ctx)
    if views is None:
        return {}
    return {a.column: a for a in views.earlier_answers if a.topic == topic}


def settled_answer(premise: SettledPremise) -> dict[str, Any]:
    """What lets an answer of an earlier run stand as the researcher's now, the one rule for every
    stage: the record the Platform holds for this file says the researcher answered at a gate and
    confirmed it, and the answer is that gate's, deciding the very kind, subject and value of the
    record (the answer a write must rest on, as ``answer``); words they typed stand as ``quote:``
    with the words. Empty when the record does not say so: the stage then writes the value as its
    own, citing the earlier answer."""
    record = premise.record
    ref = record.answer_ref or ""
    if record.by != "researcher" or record.status != "confirmed":
        return {}
    if ref.startswith("gate:") and ref.removeprefix("gate:"):
        said = Answer(
            option_id="settled",
            label="settled",
            text="",
            by="researcher",
            gate_id=ref.removeprefix("gate:"),
            sets=[OptionSets(kind=record.kind, subject=record.subject, value=record.value)],
        )
        return {"answer_ref": ref, "answer": said}
    if ref.startswith("quote:"):
        return {"answer_ref": ref, "said": record.reason}
    return {}


def earlier_orders(ctx: RunContext, exposures: Sequence[Sequence[str]]) -> list[Decision]:
    """The researcher's earlier orders (``column_time``) that hold for a run whose hypotheses have
    these ``exposures``, each as the record a run takes: the order of a column settled against
    every one of the exposures with one word. An order settled against another exposure holds
    only as the researcher's earlier word, so it is not here; empty without views or exposures."""
    views = load_views(ctx)
    wanted = {tuple(sorted(set(e))) for e in exposures if e}
    if views is None or not wanted:
        return []
    held: dict[str, dict[tuple[str, ...], Any]] = {}
    for p in sorted(views.premises, key=lambda p: p.settled_at):
        if p.record.kind == COLUMN_TIME and p.record.value in TIME_TIERS and p.exposure:
            held.setdefault(p.record.subject, {})[tuple(sorted(set(p.exposure)))] = p
    found = []
    for by_exposure in held.values():
        chosen = [by_exposure.get(e) for e in sorted(wanted)]
        if all(c is not None for c in chosen) and len({c.record.value for c in chosen}) == 1:
            found.append(max(chosen, key=lambda c: c.settled_at).record)
    return found


def where_answered(ctx: RunContext, answer: EarlierAnswer) -> str:
    """Where an earlier answer was given, in words: earlier in this run, or in an earlier run."""
    views = load_views(ctx)
    if views is not None and answer.run_id == views.run_id:
        return "earlier in this run"
    return f"in an earlier run on this same file (run {answer.run_id[:_SHORT]})"


def same_question(kept: str | None, asked: str) -> bool:
    """Whether an earlier answer replied to the question this run would put: the same words, or
    the start of them when the Platform cut a long question and ended it with ``...``."""
    if not kept:
        return False
    if kept.endswith(_CUT):
        return asked.startswith(kept[: -len(_CUT)].rstrip())
    return kept == asked


def keep_answer(
    ctx: RunContext, topic: str, column: str, word: str, question: str | None = None
) -> None:
    """Tell the Platform what an answer of the researcher just settled, so the project keeps it
    from the moment it is given (``KeptAnswer``). Call it only after an answer the researcher
    gave (``Answer.by == "researcher"``); the Platform keeps it only when the answer was theirs."""
    kept = KeptAnswer(topic=topic, column=column, word=word, question=question)
    ctx.emit(
        f"{ctx.engine_key}.{ANSWER_KEPT}",
        kept.model_dump(mode="json", exclude_none=True),
        narrate(
            ctx,
            "answer_kept",
            f"Kept the researcher's answer: {topic} of {column} is {word}",
            topic=topic,
            column=column,
            word=word,
        ),
        check=False,
    )


def raise_request(ctx: RunContext, request: ProjectRequest) -> None:
    """Tell the Platform that this stage asks the researcher or another scope for something. The
    Platform records the request with this stage as its sender and schedules nothing from it."""
    ctx.emit(
        f"{ctx.engine_key}.{REQUEST_RAISED}",
        request.model_dump(mode="json"),
        narrate(
            ctx,
            "request_raised",
            f"Asked {request.to}: {request.kind}",
            to=request.to,
            asked=request.kind,
        ),
        check=False,
    )


class RequestArgs(BaseModel):
    to: RequestTarget = Field(description="The researcher or the scope that should act.")
    kind: RequestKind = Field(description="question, reopen, revisit, change_design or other.")
    reasons: list[str] = Field(min_length=1, description="Why you ask, in words.")
    evidence_refs: list[str] = Field(
        default_factory=list, description="Record or artifact ids the request rests on."
    )


#: What a request of each kind needs before anything happens: the Platform only records it, and no
#: stage reruns because of it. The tool says so, so no agent tells the researcher it will happen.
_WHO_ACTS = {
    "revisit": "the researcher sends the run back to that stage",
    "reopen": "the researcher reopens that stage",
    "change_design": "the stage it is addressed to reads it when it next starts",
    "question": "the researcher answers it",
}


def _request(ctx: RunContext, args: RequestArgs) -> dict[str, Any]:
    raise_request(ctx, ProjectRequest(**args.model_dump()))
    acts = _WHO_ACTS.get(args.kind, "the stage or researcher it is addressed to reads it")
    return {
        "recorded": True,
        "runs_by_itself": False,
        "note": f"request recorded; nothing runs it until {acts}. Do not tell the researcher "
        "it will be done.",
    }


class SettleArgs(BaseModel):
    request_id: str = Field(description="The record_id of an open request addressed to this stage.")
    state: Literal["answered", "declined"] = Field(
        description="answered: you acted on it or it is answered; declined: you will not act."
    )
    reason: str = Field(min_length=12, description="Why, in words the researcher can read.")


def _settle(ctx: RunContext, args: SettleArgs) -> dict[str, Any]:
    views = current_views(ctx)
    open_ids = {r.record_id for r in (views.requests if views is not None else [])}
    if args.request_id not in open_ids:
        return {"recorded": False, "note": "no open request of that id is addressed to this stage"}
    settlement = RequestSettlement(**args.model_dump())
    ctx.emit(
        f"{ctx.engine_key}.{REQUEST_SETTLED}",
        settlement.model_dump(mode="json"),
        narrate(
            ctx,
            "request_settled",
            f"Request {args.request_id} {args.state}: {args.reason}",
            request=args.request_id,
            state=args.state,
        ),
        check=False,
    )
    return {"recorded": True, "state": args.state}


def _brief(ctx: RunContext, args: _NoArgs) -> dict[str, Any]:
    views = current_views(ctx)
    if views is None:
        return NO_VIEWS
    return {
        "available": True,
        "brief": views.brief,
        "items_cut": views.brief_cut,
        "gaps": views.gaps,
        **(
            {
                "open_requests": [
                    r.model_dump(mode="json", exclude_none=True, exclude_defaults=True)
                    for r in views.requests
                ]
            }
            if views.requests
            else {}
        ),
        **({"next": "project_records opens the cut items"} if views.brief_cut else {}),
    }


def _records(ctx: RunContext, args: RecordsArgs) -> dict[str, Any]:
    views = current_views(ctx)
    if views is None:
        return NO_VIEWS
    found = [
        r
        for r in views.records
        if (args.claim_key is None or r.claim_key == args.claim_key)
        and (args.hypothesis_id is None or args.hypothesis_id in r.hypothesis_ids)
        and (args.snapshot_sha256 is None or r.snapshot_sha256 == args.snapshot_sha256)
    ]
    page = found[args.offset : args.offset + PAGE]
    end = args.offset + len(page)
    return {
        "available": True,
        "total": len(found),
        "records": [
            r.model_dump(mode="json", exclude_none=True, exclude_defaults=True) for r in page
        ],
        **({"next_offset": end} if end < len(found) else {}),
    }


def project_tools() -> list[Tool[Any]]:
    """The project tools, for the harness to hand to every agent task."""
    return [
        Tool(
            "project_brief",
            "The brief of the project: what earlier runs tested and where they got stuck, claims "
            "by status, open work and dead ends. Read it before you plan; it holds no estimate.",
            _NoArgs,
            _brief,
            memo=False,
        ),
        Tool(
            "project_records",
            "Records of earlier work in this project, newest last, filtered by claim key, "
            "hypothesis id or dataset snapshot sha256. A verdict word shows only for a record "
            "made on another snapshot than this run's. When the answer has next_offset, read "
            "again with it as the offset.",
            RecordsArgs,
            _records,
            memo=False,
        ),
        Tool(
            "project_request",
            "Ask the researcher or another scope (dataset, hypothesis, experiment_design, "
            "execution) for something: a question, to reopen or revisit their work, or to change "
            "the design. Give your reasons and the record ids they rest on. It is recorded and "
            "shown to the target; it does not start anything.",
            RequestArgs,
            _request,
            memo=False,
        ),
        Tool(
            "project_request_settle",
            "Close an open request another stage raised to this one (see the open_question "
            "entries 'project_request:' of research_ledger, or project_brief): answered when you "
            "acted on it, declined when you will not, each with your reason. Never leave a "
            "request you read without one of the two.",
            SettleArgs,
            _settle,
            memo=False,
        ),
    ]
