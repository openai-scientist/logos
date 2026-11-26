"""The dating of the columns from the documentation, once the question names its exposure and its
outcome.

An order is relative, and what separates a common cause from a column the outcome set is where
the column stands beside both ends of the question, not beside the exposure alone. So the dating
runs where both are known: before the hand-off, after the question map, in one call per batch of
columns (``describe_batch``). The stage model sees, for each column it dates, the passages of the
documentation that name it (code finds them, ``documents.passages_about``), and beside them the
passages that name the exposure and the outcome. It answers the tier with the sentence of a
listed passage it rests on, or unknown when the passages state no time. The tier is about when the
value was determined, not when it was written down; a passage that gives only the occasion of
writing dates the value there. A value that refers to an earlier time but was written down at the
outcome's occasion or later keeps its earlier tier; the model says so apart (``recorded_later``),
so that the occasion of writing is not taken for the tier. The card states it as a limit once the
independent reading finds it too and the tier stands (``time_reading.state_recorded_later``).

Code keeps the passage through the same path as the agent's ``time_quote``: the sentence is
widened to the listed entry that holds it (``documents.listed_around``), then
``time_quote_refusal`` and ``claim_of``. A kept passage becomes the tier's evidence, marked
model; the tier is the agent's and stands only when the independent reading
(``time_reading``) allows it. A column whose passages state no time, or whose passage is not
kept, keeps its tier and gets a gap of the card, which also keeps it from being dated again.

Dated: every column but a key whose tier in force is not the researcher's and cites no passage of
the documentation. Nothing runs when the question lacks an exposure or an outcome, or when no
listed column has a passage."""

from __future__ import annotations

import json
from typing import Any, Literal

from logos_contract.handoff_dataset import TIME_TIERS
from logos_contract.handoff_decisions import COLUMN_TIME
from logos_engine import Finish
from logos_engine.agent import Trace, run_call_blocking
from logos_engine.context import RunContext
from logos_engine.framing import RULE
from logos_engine.harness import Actor, Workspace
from pydantic import BaseModel

from logos_dataset import documents, ledger, time_reading
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.workspace import dictionary_of, put

#: The start of a gap of the card this dating left on a column.
GAP = "dating:"
_DOCUMENTED = ("passage:document:", "passage:codebook:")

SYSTEM = f"""You place the columns of a table on its timeline from its documentation. For each \
listed column you see its name, its meaning when known, and the passages of the documentation \
that name it. Beside them you see the exposure and the outcome of the research question, each \
with the passages that name it.

Give each listed column one tier, read against both ends of the question. A tier is about when \
the column's value was determined: the time the value refers to (the state, period or event it \
describes), not the occasion it was written down. A value recalled, reported, entered, copied or \
totalled later still refers to its own time, and a count or total over a period refers to that \
period. When the passages give only the occasion the value was \
written down, take that occasion as when it was determined: a value is never determined later \
than it is written down, and nothing earlier is stated.
- before: a fixed trait, or determined earlier than the exposure acts, and not set by the outcome;
- concurrent: determined while or after the exposure acts and earlier than the outcome, so the \
exposure may have changed it;
- after: determined at the same occasion as the outcome or later, or set from the outcome or \
derived from it in whatever words (a value assigned from the measurement the outcome records), \
so the outcome may have changed it;
- unknown: its passages do not say when it is determined or recorded.
The exposure itself is concurrent when a passage dates it; the outcome itself is concurrent or \
after. With a tier other than unknown, copy into quote the sentence of one of the column's own \
listed passages that states when the value is determined, or, when they give only that, when or \
by whom it is recorded, exactly. With unknown, send no quote. Set recorded_later true when a \
passage says the value was written down, recalled, reported or copied at the outcome's occasion \
or later although it refers to an earlier time. Never infer a time from a column's name. Answer \
every listed column once.

{RULE}"""


class ColumnTier(BaseModel):
    column: str
    tier: Literal["before", "concurrent", "after", "unknown"]
    quote: str = ""
    recorded_later: bool = False


class TierAnswer(BaseModel):
    columns: list[ColumnTier]


def _dated_before(ws: Workspace) -> set[str]:
    """The columns this dating already left a gap on."""
    gaps = (ws.get("data_card") or {}).get("gaps") or []
    return {g.removeprefix(GAP).split(":", 1)[0].strip() for g in gaps if g.startswith(GAP)}


def _undated(ws: Workspace) -> list[str]:
    """The columns to date: no key, no tier of the researcher, no passage cited, no gap left."""
    held = ledger.held(ws)
    skipped = _dated_before(ws)
    found = []
    for row in dictionary_of(ws):
        column = row["column"]
        if row.get("role") == "key" or column in skipped:
            continue
        record = ledger.in_force(held, COLUMN_TIME, column)
        cites = record is not None and any(r.startswith(_DOCUMENTED) for r in record.evidence_refs)
        if cites or (record is not None and record.by == "researcher"):
            continue
        found.append(column)
    return found


def _problems(answer: TierAnswer, passages: dict[str, list[str]]) -> list[str]:
    columns = list(passages)
    said = [c.column for c in answer.columns]
    problems = []
    if missing := [c for c in columns if c not in said]:
        problems.append(f"answer every listed column; missing: {', '.join(missing)}")
    if extra := sorted({c for c in said if c not in columns or said.count(c) > 1}):
        problems.append(f"answer each listed column once and no other: {', '.join(extra)}")
    for found in answer.columns:
        if found.column in passages:
            problems += _item_problems(found, passages)
    return problems


def _item_problems(found: ColumnTier, passages: dict[str, list[str]]) -> list[str]:
    if found.tier == "unknown":
        return [f"{found.column}: an unknown tier has no quote"] if found.quote.strip() else []
    wanted = documents._flat(found.quote)
    if not wanted or not any(wanted in documents._flat(p) for p in passages[found.column]):
        return [
            f"{found.column}: copy the quote exactly from one of its own listed passages, or say "
            "unknown"
        ]
    return []


def _standing(answer: TierAnswer, passages: dict[str, list[str]]) -> list[ColumnTier]:
    """The answered columns that stand on their own: listed, answered once, quote from their own
    passages. A column that fails is left undated; the others are kept."""
    said = [c.column for c in answer.columns]
    return [
        found
        for found in answer.columns
        if found.column in passages
        and said.count(found.column) == 1
        and not _item_problems(found, passages)
    ]


def _kept(
    ctx: RunContext, ws: Workspace, found: ColumnTier, listed: list[str]
) -> tuple[dict[str, Any] | None, str]:
    """The claim a dated tier stands on, or why its passage is not kept."""
    if found.tier not in TIME_TIERS:
        return None, "the documentation names it but states no time for it"
    quote = documents.listed_around(listed, found.quote)
    refused = documents.time_quote_refusal(ws, found.column, quote, ctx.settings.quote_min_chars)
    claim = None if refused else documents.claim_of(ws, found.column, quote)
    if claim is None:
        why = refused or "it does not name the column"
        return None, f"the passage given for its tier is not kept: {why}"
    return claim, ""


def date(ctx: RunContext, ws: Workspace) -> None:
    """Date the columns from the passages that name them, against the exposure and the outcome
    (see the module). A call that fails changes nothing."""
    exposure, outcome = time_reading.anchors(ws)
    if exposure is None or outcome is None or not documents.documents_of(ws):
        return
    limit, max_chars = ctx.settings.dating_passages, ctx.settings.dating_passage_chars
    passages = documents.passages_about(ws, _undated(ws), limit=limit, max_chars=max_chars)
    if not passages:
        return
    ends = {
        "exposure": time_reading.anchor_view(ws, exposure, limit=limit, max_chars=max_chars),
        "outcome": time_reading.anchor_view(ws, outcome, limit=limit, max_chars=max_chars),
    }
    rows = {r["column"]: r for r in dictionary_of(ws)}
    names = list(passages)
    size = ctx.settings.describe_batch
    answers: list[tuple[ColumnTier, list[str]]] = []
    for start in range(0, len(names), size):
        ctx.checkpoint()
        batch = {n: passages[n] for n in names[start : start + size]}
        task = json.dumps(
            {
                **ends,
                "columns": [
                    {"column": n, "meaning": rows[n].get("meaning") or "", "passages": batch[n]}
                    for n in batch
                ],
            },
            ensure_ascii=False,
        )

        def check(
            answer: TierAnswer, trace: Trace, batch: dict[str, list[str]] = batch
        ) -> list[str]:
            return [] if trace.final else _problems(answer, batch)

        result = run_call_blocking(
            ctx,
            "date-columns",
            role="stage",
            system=SYSTEM,
            task=task,
            finish=Finish(TierAnswer, check),
            repairs=1,
        )
        if result.output is None:
            continue
        answers += [(found, batch[found.column]) for found in _standing(result.output, batch)]
    gaps, dated = [], False
    for found, listed in answers:
        claim, why = _kept(ctx, ws, found, listed)
        if claim is None:
            gaps.append(f"{GAP} {found.column}: {why}")
            continue
        row = rows[found.column]
        reasons = {k: v for k, v in (row.get("reasons") or {}).items() if k != "time_axis"}
        rows[found.column] = {
            **row,
            "time_axis": found.tier,
            "time_claim": claim,
            "reasons": reasons,
            "source_marks": {**(row.get("source_marks") or {}), "time_axis": "model"},
        }
        dated = True
    if dated:
        put(ws, "dictionary", list(rows.values()), Actor.agent)
    if gaps:
        ws.update(
            "data_card",
            lambda held: to_jsonable(
                {**held, "gaps": list(dict.fromkeys([*(held.get("gaps") or []), *gaps]))}
            ),
            Actor.agent,
        )
