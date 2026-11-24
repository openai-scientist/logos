"""Read-only tools over the project views the Platform sent with the run, the earlier answers of
the researcher they hold, and the event that tells the Platform what an answer settled.

The views are one frozen input file (``PROJECT_VIEWS``), so a replay reads the same copy. The
tools change nothing and pass no action pipeline. They answer from the file alone: a record holds
no estimate, interval or p value, and a verdict word only when the record is from another dataset
snapshot than this run's (the Platform decided that when it wrote the file)."""

import json
from collections.abc import Sequence
from typing import Any

from logos_contract.artifacts import (
    ANSWER_KEPT,
    PROJECT_VIEWS,
    EarlierAnswer,
    KeptAnswer,
    ProjectViews,
)
from logos_contract.handoff_decisions import COLUMN_TIME, TIME_TIERS, Decision
from pydantic import BaseModel, Field, ValidationError

from ..agent import Tool
from ..context import RunContext
from ..narrate import narrate

PROJECT_TOOL_NAMES = ("project_brief", "project_records")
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


def _brief(ctx: RunContext, args: _NoArgs) -> dict[str, Any]:
    views = load_views(ctx)
    if views is None:
        return NO_VIEWS
    return {
        "available": True,
        "brief": views.brief,
        "items_cut": views.brief_cut,
        "gaps": views.gaps,
        **({"next": "project_records opens the cut items"} if views.brief_cut else {}),
    }


def _records(ctx: RunContext, args: RecordsArgs) -> dict[str, Any]:
    views = load_views(ctx)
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
    """The two tools, for the harness to hand to every agent task."""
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
    ]
