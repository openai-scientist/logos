"""An independent reading of the passages the agent's tiers cite.

A passage of the documentation grounds an agent's tier of a column (``column_time``) only when a
second reading of that passage alone allows the same tier (``logos_engine.decisions.grounded``).
``read`` makes that reading once per stage, before the hand-off, in one call for every tier that
cites a passage and has not been read for its passage. The review model sees, for each column,
its name and the quote, and beside them the passages of the documentation that name the exposure
and the outcome of the question (code finds them, ``documents.passages_about``). It never sees
the agent's tier or reason.

It answers two questions apart, each with the sentence of the passage it rests on, or none when
the passage does not say: when is the column's value determined relative to the exposure, and is
it determined before, at the occasion of, after or from the outcome. Both are about the time the
value refers to, not the occasion it was written down; a passage that gives only the occasion of
writing dates the value there, the latest it can be. A value written down at the outcome's
occasion or later that refers to an earlier time keeps its earlier tier; the reading says so
apart (``recorded_later``, with its sentence) and the card states it as a limit, since a value
recalled then may be coloured by the outcome. Time is not role: a column set at the
outcome's occasion was not changed by the exposure in any way the first question sees, yet the
outcome may have set it, so the second question is asked directly. Code then derives the tiers
both answers allow (``allowed``); the agent's tier stands only when it is one of them. Each
record is written again with the reading beside it (``Decision.time_reading``): it stands when
the reading allows it and stays proposed when it does not, with both kept. The binding of a
passage to its column is code's (``documents.claim_of``); what the passage says of time is the
model's: no word list decides it."""

from __future__ import annotations

import json
from typing import Literal

from logos_contract.handoff_decisions import COLUMN_TIME, TimeReading
from logos_engine import Finish
from logos_engine.agent import Trace, run_call_blocking
from logos_engine.context import RunContext
from logos_engine.framing import RULE
from logos_engine.harness import Actor, Workspace
from pydantic import BaseModel

from logos_dataset import documents, ledger
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.workspace import outcome_column, question_rows

TIERS = ("before", "concurrent", "after")
#: The refs of a passage of the documentation a tier may cite.
_DOCUMENTED = ("passage:document:", "passage:codebook:")

SYSTEM = f"""You read passages of a table's documentation. For each listed column you see its \
name and one passage that names it. Beside them you see the passages that name the exposure and \
the outcome of the research question, when the question names them. Nothing else.

Answer two questions apart for each column, from its own passage read beside those of the \
exposure and the outcome. Both ask when the column's value was determined: the time the value \
refers to (the state, period or event it describes), not the occasion it was written down. A \
value recalled, reported, entered, copied or totalled later still refers to its own time, and a \
count or total over a period refers to that period. When the passage \
gives only the occasion the value was written down, take that occasion as when it was determined: \
a value is never determined later than it is written down, and nothing earlier is stated.

exposure: when is the column's value determined, relative to the exposure?
- fixed: an inborn or fixed trait, which nothing done to the unit changes;
- before: determined earlier than the exposure acts;
- after: determined while or after the exposure acts, so the exposure may have changed it;
- unknown: the passage does not say.

outcome: when is the column's value determined, relative to the outcome?
- before: determined earlier than the outcome;
- at: determined at the same occasion as the outcome, or by the same act;
- after: determined later than the outcome;
- from: set from the outcome or derived from it, in whatever words: a value assigned from the \
measurement the outcome records is from it;
- unknown: the passage does not say.

recorded_later: true when the passage says the value was written down, recalled, reported or \
copied at the outcome's occasion or later although it refers to an earlier time; copy that \
sentence into recorded_sentence. Otherwise false, with recorded_sentence empty.

For each answer other than unknown, copy into its sentence field the sentence of the column's \
own passage that the answer rests on, exactly. For unknown, leave the sentence empty: say \
unknown whenever the passage does not state it, and never infer a time from the column's name. \
For the exposure itself answer only the outcome question (exposure: unknown); for the outcome \
itself answer only the exposure question (outcome: unknown). When no exposure or no outcome is \
named, answer about any exposure, or any outcome, the passages speak of. Answer every listed \
column once.

{RULE}"""


class ColumnReading(BaseModel):
    column: str
    exposure: Literal["fixed", "before", "after", "unknown"]
    exposure_sentence: str = ""
    outcome: Literal["before", "at", "after", "from", "unknown"]
    outcome_sentence: str = ""
    recorded_later: bool = False
    recorded_sentence: str = ""


class TierAnswer(BaseModel):
    columns: list[ColumnReading]


def allowed(exposure: str | None, outcome: str | None) -> set[str]:
    """The tiers two answers allow, each about when the value was determined. ``exposure`` is
    None for the exposure itself, ``outcome`` for the outcome itself: that question is not asked
    of it. A fixed trait stays before unless the outcome sets it; a column the outcome sets, or
    one determined at its occasion or later and not before the exposure, is after; answers that
    contradict each other (determined before the exposure yet at the outcome) allow nothing, nor
    does a passage that states neither."""
    if exposure is None:  # the exposure acts at its own time, before or at the outcome's
        return {"concurrent"} if outcome in ("before", "at") else set()
    if outcome is None:  # the outcome is recorded once the exposure acted
        return {"concurrent", "after"} if exposure == "after" else set()
    found = set()
    if exposure == "fixed" and outcome != "from":
        found.add("before")
    if exposure == "before" and outcome in ("before", "unknown"):
        found.add("before")
    if exposure == "after" and outcome in ("before", "unknown"):
        found.add("concurrent")
    if outcome in ("at", "after", "from") and exposure in ("after", "unknown"):
        found.add("after")
    return found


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


def anchors(ws: Workspace) -> tuple[str | None, str | None]:
    """The exposure and the outcome of the question, when it names them."""
    exposure = next(
        (r["column"] for r in question_rows(ws) if r.get("kind") == "exposure" and r.get("column")),
        None,
    )
    outcome = outcome_column(ws) or next(
        (r["column"] for r in question_rows(ws) if r.get("kind") == "outcome" and r.get("column")),
        None,
    )
    return exposure, outcome


def anchor_view(
    ws: Workspace, column: str | None, *, limit: int, max_chars: int
) -> dict[str, object] | None:
    """An end of the question with the passages of the documentation that name it."""
    if column is None:
        return None
    found = documents.passages_about(ws, [column], limit=limit, max_chars=max_chars)
    return {"column": column, "passages": found.get(column, [])}


def _problems(answer: TierAnswer, passages: dict[str, str]) -> list[str]:
    columns = list(passages)
    said = [c.column for c in answer.columns]
    problems = []
    if missing := [c for c in columns if c not in said]:
        problems.append(f"answer every listed column; missing: {', '.join(missing)}")
    if extra := sorted({c for c in said if c not in columns or said.count(c) > 1}):
        problems.append(f"answer each listed column once and no other: {', '.join(extra)}")
    for found in answer.columns:
        problems += _item_problems(found, passages)
    return problems


def _item_problems(found: ColumnReading, passages: dict[str, str]) -> list[str]:
    problems = []
    held = documents._flat(passages.get(found.column, ""))
    for question, value, sentence in (
        ("exposure", found.exposure, found.exposure_sentence),
        ("outcome", found.outcome, found.outcome_sentence),
    ):
        if value == "unknown" and sentence.strip():
            problems.append(f"{found.column}: an unknown {question} answer has no sentence")
        elif value != "unknown" and not (sentence.strip() and documents._flat(sentence) in held):
            problems.append(
                f"{found.column}: the {question} answer needs the sentence of its own passage "
                "it rests on, copied exactly; say unknown when the passage does not say"
            )
    sentence = found.recorded_sentence.strip()
    if found.recorded_later != bool(sentence and documents._flat(sentence) in held):
        problems.append(
            f"{found.column}: recorded_later true needs the sentence of its own passage that "
            "says so, copied exactly; false has no sentence"
        )
    return problems


def _standing(answer: TierAnswer, passages: dict[str, str]) -> list[ColumnReading]:
    """The answered columns that stand on their own: listed, answered once, each sentence from
    its own passage. A column that fails keeps its proposed tier; the others are read."""
    said = [c.column for c in answer.columns]
    return [
        found
        for found in answer.columns
        if found.column in passages
        and said.count(found.column) == 1
        and not _item_problems(found, passages)
    ]


def read(ctx: RunContext, ws: Workspace) -> None:
    """Read every cited passage not read yet in one call, and write each tier again with its
    reading (see the module). A call that fails leaves the tiers proposed."""
    cited = _cited(ws)
    if not cited:
        return
    columns = sorted(cited)
    passages = {c: cited[c][2] for c in columns}
    exposure, outcome = anchors(ws)
    limit, max_chars = ctx.settings.dating_passages, ctx.settings.dating_passage_chars
    task = json.dumps(
        {
            "exposure": anchor_view(ws, exposure, limit=limit, max_chars=max_chars),
            "outcome": anchor_view(ws, outcome, limit=limit, max_chars=max_chars),
            "columns": [{"column": c, "passage": passages[c]} for c in columns],
        },
        ensure_ascii=False,
    )

    def check(answer: TierAnswer, trace: Trace) -> list[str]:
        return [] if trace.final else _problems(answer, passages)

    result = run_call_blocking(
        ctx,
        "time-passages",
        role="review",
        system=SYSTEM,
        task=task,
        finish=Finish(TierAnswer, check),
        repairs=1,
    )
    if result.output is None:
        return
    recalled = []
    for found in _standing(result.output, passages):
        tier, ref, _ = cited[found.column]
        record = ledger.in_force(ledger.held(ws), COLUMN_TIME, found.column)
        if record is None:
            continue
        on_exposure = None if found.column == exposure else found.exposure
        on_outcome = None if found.column == outcome else found.outcome
        tiers = allowed(on_exposure, on_outcome)
        given = tier if tier in tiers else next((t for t in TIERS if t in tiers), "unknown")
        ledger.reread(
            ws,
            record,
            TimeReading(
                ref=ref,
                tier=given,
                sentence=found.exposure_sentence.strip() if on_exposure else "",
                agrees=tier in tiers,
                exposure_answer=on_exposure,
                outcome_answer=on_outcome,
                outcome_sentence=found.outcome_sentence.strip() if on_outcome else "",
                recorded_later=found.recorded_later or None,
                recorded_sentence=found.recorded_sentence.strip() if found.recorded_later else "",
            ),
        )
        if found.recorded_later and tier in tiers and tier in ("before", "concurrent"):
            recalled.append(found.column)
    state_recorded_later(ws, recalled)


def state_recorded_later(ws: Workspace, columns: list[str]) -> None:
    """State on the card, as a limit, each column whose value refers to a time before the outcome
    but was written down at the outcome's occasion or later."""
    if not columns:
        return
    lines = [
        f"{c}: its value refers to a time before the outcome but was written down at the "
        "outcome's occasion or later; a value recalled then may be coloured by the outcome."
        for c in columns
    ]
    ws.update(
        "data_card",
        lambda held: to_jsonable(
            {**held, "caveats": list(dict.fromkeys([*(held.get("caveats") or []), *lines]))}
        ),
        Actor.agent,
    )
