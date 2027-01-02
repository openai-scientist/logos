"""Guided runs: a review at the end of a group of stages, so a researcher new to the craft sees what
the stages did, what to look at, and what it becomes in the paper before the run goes on.

Code only: every line is read from the artifacts the stages wrote, never written by a model. The
researcher continues, writes a note (handed to the model stages after the review, in their task,
and kept in the review's artifact), or continues and asks not to be stopped at reviews again.
Runs with ``stage_reviews`` off, and runs in auto mode, skip every review."""

from __future__ import annotations

from collections import Counter
from typing import Any

from logos_contract import InteractionMode
from logos_engine import AskOption, RunContext, StepResult

from logos_writing.steps.common import (
    CLAIM_CEILING,
    DATA_REPORT,
    DEBATE,
    EVIDENCE_LEDGER,
    INTAKE_CHECKS,
    INTAKE_ISSUES,
    RULINGS,
    STATEMENTS,
    TOULMIN,
    decisions_of,
    stage_event,
)

REVIEW_SCHEMA = "writing.stage_review/v1"
#: The reviews in the order the engine runs them: the step key, the stages it closes, its file.
REVIEWS: dict[str, tuple[str, str]] = {
    "review_intake": ("S00", "StageReview_intake.json"),
    "review_record": ("S01–S02", "StageReview_record.json"),
    "review_statements": ("S03", "StageReview_statements.json"),
    "review_argument": ("S04–S05", "StageReview_argument.json"),
}
#: The model steps a note can be handed to, in the order the engine runs them.
NOTE_READERS = ("data_report", "axis", "debate", "toulmin", "outline")
#: Where each review sits among them: a note goes to the readers after it.
AFTER = {
    "review_intake": 0,
    "review_record": 1,
    "review_statements": 2,
    "review_argument": 4,
}
#: What each kind of item the paper may not use becomes in it.
MEANS = {
    "deferred_hypothesis": "named as not tested; never argued",
    "unused_input": "left out of the planned models",
    "source_quarantined": "never cited",
    "source_unresolved": "never cited until it resolves",
    "source_data_conflict": "not printed until it is settled",
    "cite_only": "may be cited, never quoted",
}
FADE = "fade"


def _plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"


# ---------- what each group of stages did, what to look at, what it becomes ----------
def recap_intake(ctx: RunContext) -> dict[str, Any]:
    checks = ctx.read_json("intake", INTAKE_CHECKS)["checks"]
    issues = ctx.read_json("intake", INTAKE_ISSUES)["issues"]
    status = Counter(c["status"] for c in checks)
    parts = len({c["part"] for c in checks})
    kinds = Counter(i["kind"] for i in issues)
    order = list(MEANS)
    ranked = sorted(issues, key=lambda i: order.index(i["kind"]) if i["kind"] in order else 99)
    return {
        "did": [
            f"{status.get('ok', 0)} of {len(checks)} checks passed on {parts} parts of the package"
            + (f"; {_plural(status['warn'], 'note')}" if status.get("warn") else ""),
            f"{_plural(len(issues), 'item')} the paper may not use: "
            + ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in kinds.items()),
        ],
        "check": [
            {"what": f"{i['id']}: {i['why']}", "artifact": INTAKE_ISSUES, "id": i["id"]}
            for i in ranked[:3]
        ],
        "becomes": [
            {"item": i["id"], "effect": MEANS[i["kind"]]} for i in ranked if i["kind"] in MEANS
        ][:6],
    }


def recap_record(ctx: RunContext) -> dict[str, Any]:
    ceiling = ctx.read_json("data_report", CLAIM_CEILING)
    report = ctx.read_json("data_report", DATA_REPORT)
    ledger = ctx.read_json("evidence", EVIDENCE_LEDGER)
    fields = report["fields"]
    attention = [f for f in fields if f.get("status") in ("partial", "qualified")]
    recomputed = ledger.get("recomputed", [])
    refs = ledger.get("references", [])
    entries = ledger.get("ledger", [])
    c = ceiling.get("ceiling", {})
    effects = [
        {
            "item": "claim ceiling",
            "effect": f"findings are worded no stronger than “{c.get('strength', '?')}”",
        }
    ]
    if c.get("causes") == "never":
        effects.append({"item": "causes", "effect": "no sentence says one thing causes another"})
    if c.get("significant") == "never":
        effects.append({"item": "significance", "effect": "the word “significant” is not used"})
    effects += [
        {"item": f["field_id"], "effect": f"{f['label']}: reported as {f['becomes'] or 'a limit'}"}
        for f in attention[:3]
    ]
    return {
        "did": [
            f"{len(fields)} fields of the standard report laid; "
            f"{_plural(len(attention), 'field')} partial or qualified",
            f"{len(entries)} values in the ledger from {_plural(len(refs), 'source')}; "
            f"{sum(r['match'] for r in recomputed)} of {len(recomputed)} recomputed values match",
            "blocked: no claim may be made"
            if ceiling.get("blocked")
            else f"claim ceiling: “{c.get('strength', '?')}”",
        ],
        "check": [
            {"what": f"{f['label']}: {f['value']}", "artifact": DATA_REPORT, "id": f["field_id"]}
            for f in attention[:3]
        ],
        "becomes": effects,
    }


def recap_statements(ctx: RunContext) -> dict[str, Any]:
    statements = ctx.read_json("axis", STATEMENTS)["statements"]
    types = Counter(s["type"] for s in statements)
    findings = [s for s in statements if s["type"] == "finding"]
    status = Counter(s["status"] for s in statements)
    not_firm = [s for s in findings if s["status"] not in ("supported", "established", "tested")]
    return {
        "did": [
            f"{len(statements)} statements labelled: "
            + ", ".join(f"{n} {t.replace('_', ' ')}" for t, n in types.most_common()),
            "; ".join(
                f"{s['statement_id']} ({s.get('hypothesis_id') or 'no hypothesis'}): {s['status']}"
                for s in findings
            )
            or "no finding",
        ],
        "check": [
            {
                "what": f"{s['statement_id']} is {s['status']}: {s['text']}",
                "artifact": STATEMENTS,
                "id": s["statement_id"],
            }
            for s in not_firm[:3]
        ]
        + (
            [{"what": f"{status['blocked']} blocked", "artifact": STATEMENTS, "id": ""}]
            if status.get("blocked")
            else []
        )
        + [
            {
                "what": f"{d['statement']} is set beside no prior study: "
                + (d.get("why") or "no reason given"),
                "artifact": STATEMENTS,
                "id": d["statement"],
            }
            for d in decisions_of(ctx, "axis")
            if d.get("stop") == "comparison"
        ],
        "becomes": [
            {"item": s["statement_id"], "effect": f"written as {s['status'].replace('_', ' ')}"}
            for s in findings
        ],
    }


def recap_argument(ctx: RunContext) -> dict[str, Any]:
    exchanges = ctx.read_json("debate", DEBATE)["exchanges"]
    rulings = ctx.read_json("debate", RULINGS)["claims"]
    cards = ctx.read_json("toulmin", TOULMIN)["cards"]
    outcome = Counter(x["outcome"] for x in exchanges)
    mine = [x for x in exchanges if x.get("critic") == "researcher"]
    reconstructed = [c for c in cards if c.get("reconstructed")]
    return {
        "did": [
            f"{_plural(len(rulings), 'claim')} argued in {_plural(len(exchanges), 'exchange')}: "
            f"{outcome.get('conceded', 0)} conceded, {outcome.get('upheld', 0)} upheld, "
            f"{outcome.get('closed_from_record', 0)} settled from the record"
            + (f"; {_plural(len(mine), 'objection')} of yours" if mine else ""),
            f"{_plural(len(cards), 'claim')} drawn in six parts; "
            f"{_plural(len(reconstructed), 'warrant')} no source states"
            + (
                f" ({sum(bool(c.get('endorsed')) for c in reconstructed)} endorsed by you)"
                if reconstructed
                else ""
            ),
        ],
        "check": [
            {
                "what": f"{x['claim_id']}: the challenge stands: {x.get('challenge', '')}",
                "artifact": DEBATE,
                "id": x["exchange_id"],
            }
            for x in exchanges
            if x["outcome"] == "upheld"
        ][:2]
        + [
            {
                "what": f"{c['claim_id']}: warrant no source states: {c['warrant']}",
                "artifact": TOULMIN,
                "id": c["claim_id"],
            }
            for c in reconstructed
            if not c.get("endorsed")
        ][:2],
        "becomes": [
            {
                "item": c["claim_id"],
                "effect": f"the claim's sentence carries “{c['main_qualifier']}”",
            }
            for c in cards
            if c.get("main_qualifier")
        ],
    }


RECAP = {
    "review_intake": recap_intake,
    "review_record": recap_record,
    "review_statements": recap_statements,
    "review_argument": recap_argument,
}
TITLE = {
    "review_intake": "What the experiment handed over",
    "review_record": "The study described and its evidence",
    "review_statements": "Every statement labelled",
    "review_argument": "The claims argued and drawn",
}


def _earlier(ctx: RunContext, key: str) -> list[dict[str, Any]]:
    """The reviews already held in this run, in order."""
    keys = list(REVIEWS)
    out = []
    for k in keys[: keys.index(key)]:
        name = REVIEWS[k][1]
        if ctx.exists(k, name):
            out.append(ctx.read_json(k, name))
    return out


def researcher_notes(ctx: RunContext, reader: str) -> list[dict[str, str]]:
    """The notes the researcher wrote at the reviews before ``reader``, handed to it."""
    out = []
    exists = getattr(ctx, "exists", None)
    if exists is None:
        return out
    for key, (stages, name) in REVIEWS.items():
        if not exists(key, name):
            continue
        body = ctx.read_json(key, name)
        if body.get("note") and reader in body.get("handed_to", []):
            out.append({"after": stages, "note": body["note"]})
    return out


def run(ctx: RunContext, key: str) -> StepResult:
    stages, name = REVIEWS[key]
    if not ctx.settings.stage_reviews or ctx.mode == InteractionMode.auto:
        return StepResult(outputs={})
    if any(r.get("answer") == FADE for r in _earlier(ctx, key)):
        return StepResult(outputs={})
    recap = RECAP[key](ctx)
    readers = list(NOTE_READERS[AFTER[key] :])
    body: dict[str, Any] = {
        "review": key,
        "stages": stages,
        "title": TITLE[key],
        **recap,
        "handed_to": readers,
        "answer": None,
        "note": "",
    }
    stage_event(
        ctx,
        "stage_review",
        {k: body[k] for k in ("review", "stages", "title", "did", "check", "becomes", "handed_to")},
        summary=f"Review: {TITLE[key]}",
    )
    answer = ctx.ask(
        f"{TITLE[key]}: read what these stages did, then go on.",
        [
            AskOption(id="continue", label="Continue"),
            AskOption(id=FADE, label="Continue, and stop only at decisions from now on"),
        ],
        "continue",
        "A review stop of a guided run: nothing is wrong. Write a note instead to hand it to the "
        f"stages that use a model next ({', '.join(readers) or 'none'}).",
    )
    body["answer"] = answer.option_id
    if answer.option_id == "other":
        body["note"] = answer.text.strip()
    return StepResult(outputs={name: body})
