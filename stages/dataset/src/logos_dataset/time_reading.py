"""An independent reading of the passages the agent's tiers cite.

A passage of the documentation grounds an agent's tier of a column (``column_time``) only when a
second reading of that passage alone gives the same tier (``logos_engine.decisions.grounded``).
``read`` makes that reading once per stage, before the hand-off, in one call for every tier that
cites a passage and has not been read for its passage and value: the review model sees, for each
column, its name, the quote and the quote of the exposure's own passage when there is one. It
never sees the agent's tier or reason. Each record is then written again with the reading beside
it (``Decision.time_reading``): it stands when the two agree and stays proposed when they do not,
with both kept. The binding of a passage to its column is code's (``documents.claim_of``); what
the passage says of time is the model's: no word list decides it."""

from __future__ import annotations

import json
from typing import Literal

from logos_contract.handoff_decisions import COLUMN_TIME, TimeReading
from logos_engine import Finish
from logos_engine.agent import Trace, run_call_blocking
from logos_engine.context import RunContext
from logos_engine.framing import RULE
from logos_engine.harness import Workspace
from pydantic import BaseModel, Field

from logos_dataset import ledger
from logos_dataset.workspace import question_rows

TIERS = ("before", "concurrent", "after")
#: The refs of a passage of the documentation a tier may cite.
_DOCUMENTED = ("passage:document:", "passage:codebook:")

SYSTEM = f"""You read passages of a table's documentation. For each listed column you see its \
name, one passage that names it, and the passage about the exposure of the research question \
when there is one. Nothing else.

Say what the passage alone says about one question: could the exposure have changed this column?
- before: the column is fixed (an inborn or fixed trait) or recorded earlier than any exposure \
can act;
- concurrent: it is recorded while or after the exposure acts, so the exposure may have changed it;
- after: it is recorded later than, or derived from, an outcome;
- unknown: the passage does not say when the column is recorded or fixed.
Give one sentence on why, from the words of the passage. Say unknown whenever the passage does not \
state a time; never infer one from the column's name. Answer every listed column once.

{RULE}"""


class ColumnTier(BaseModel):
    column: str
    tier: Literal["before", "concurrent", "after", "unknown"]
    sentence: str = Field(min_length=1)


class TierAnswer(BaseModel):
    columns: list[ColumnTier]


def _cited(ws: Workspace) -> dict[str, tuple[str, str, str]]:
    """Each column whose tier in force is the agent's, cites a passage of the documentation, and
    has no reading of that passage for that tier: column to (tier, ref, quote)."""
    found = {}
    held = ledger.held(ws)
    for column in dict.fromkeys(r.subject for r in held if r.kind == COLUMN_TIME):
        record = ledger.in_force(held, COLUMN_TIME, column)
        if record is None or record.by != "agent" or record.value not in TIERS:
            continue
        ref = next((r for r in record.evidence_refs if r.startswith(_DOCUMENTED)), None)
        if ref is None or not record.reason:
            continue
        if record.time_reading is not None and record.time_reading.ref == ref:
            continue  # read already, for this record
        found[column] = (str(record.value), ref, record.reason)
    return found


def _exposure_quote(ws: Workspace) -> dict[str, str] | None:
    """The exposure of the question and the quote of its own passage, when one is recorded."""
    exposure = next(
        (r["column"] for r in question_rows(ws) if r.get("kind") == "exposure" and r.get("column")),
        None,
    )
    if exposure is None:
        return None
    record = ledger.in_force(ledger.held(ws), COLUMN_TIME, exposure)
    cites = record is not None and any(r.startswith(_DOCUMENTED) for r in record.evidence_refs)
    return {"column": exposure, "passage": record.reason if cites and record else ""}


def _problems(answer: TierAnswer, columns: list[str]) -> list[str]:
    said = [c.column for c in answer.columns]
    problems = []
    if missing := [c for c in columns if c not in said]:
        problems.append(f"answer every listed column; missing: {', '.join(missing)}")
    if extra := sorted({c for c in said if c not in columns or said.count(c) > 1}):
        problems.append(f"answer each listed column once and no other: {', '.join(extra)}")
    return problems


def read(ctx: RunContext, ws: Workspace) -> None:
    """Read every cited passage not read yet in one call, and write each tier again with its
    reading (see the module). A call that fails leaves the tiers proposed."""
    cited = _cited(ws)
    if not cited:
        return
    columns = sorted(cited)
    exposure = _exposure_quote(ws)
    task = json.dumps(
        {
            "exposure": exposure,
            "columns": [{"column": c, "passage": cited[c][2]} for c in columns],
        },
        ensure_ascii=False,
    )

    def check(answer: TierAnswer, trace: Trace) -> list[str]:
        return [] if trace.final else _problems(answer, columns)

    result = run_call_blocking(
        ctx,
        "time-passages",
        role="review",
        system=SYSTEM,
        task=task,
        finish=Finish(TierAnswer, check),
        repairs=1,
    )
    if result.output is None or _problems(result.output, columns):
        return
    for found in result.output.columns:
        tier, ref, quote = cited[found.column]
        record = ledger.in_force(ledger.held(ws), COLUMN_TIME, found.column)
        if record is None:
            continue
        ledger.reread(
            ws,
            record,
            TimeReading(
                ref=ref, tier=found.tier, sentence=found.sentence, agrees=found.tier == tier
            ),
        )
