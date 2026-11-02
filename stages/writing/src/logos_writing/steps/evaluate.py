"""S07 Argument Evaluation (ASPIC+) & Validation: label every claim IN, OUT or UNDEC under
grounded semantics, set how strongly each may be worded, and freeze the graph. Only a claim that
is IN is written as a claim; a finding that is not IN is still reported, with no strength."""

from __future__ import annotations

import hashlib
import json
import re

from logos_contract import InteractionMode
from logos_engine import RunContext, StepError, StepResult
from pydantic import BaseModel

from logos_writing import checkpoints, style
from logos_writing.argument import (
    CLAIM_TYPES,
    Graph,
    Statement,
    ToulminCard,
    allowed_strength,
    grounded_labels,
)
from logos_writing.argument_plan import (
    ArgumentPlan,
    Decision,
    PlanItem,
    apply_decisions,
    build_plan,
    plan_report,
)
from logos_writing.desk import editor_comments
from logos_writing.feedback import Feedback
from logos_writing.paper import (
    CONSEQUENCE_OVERLAP,
    Frame,
    gap_qualifier,
    one_sentence_problems,
    own_words,
    scoped_gap,
    typed_verdict_problems,
)
from logos_writing.prompts import APPROVE
from logos_writing.steps.common import (
    ARGUMENT_PLAN,
    CLAIMS_VIEW,
    FROZEN,
    GRAPH,
    LABELS,
    ask,
    ceiling_of,
    erp_snapshot,
    frame_of,
    ledger_lines,
    stage_event,
)
from logos_writing.steps.debate import exchanges_of, grounds_of
from logos_writing.steps.toulmin import cards_of
from logos_writing.story import main_point
from logos_writing.tokens import render, token_keys

#: Where the researcher's decisions on the argument plan are kept between passes.
PLAN_GATE = "plan_decisions"
#: Claim strengths, weakest first.
ORDER = ["none", "suggest", "indicate", "show"]
#: Claims that reach past the data: worded at their strength exactly, and tested by their
#: opposite (8.2.2).
INTERPRETIVE = ("conclusion", "implication")


#: A word that turns a claim into its opposite.
NEGATIVE = re.compile(r"\b(?:not|no|never|neither|nor|none|cannot)\b|n't\b", re.I)


class Approved(BaseModel):
    statement_id: str
    approved_text: str
    negation: str = ""


class Approvals(BaseModel):
    claims: list[Approved]


def approval_problems(
    x: Approved, st: Statement, strength: str, qualifier: str, frame: Frame
) -> list[str]:
    """Why a claim's wording cannot be approved as it stands."""
    where = st.statement_id
    text = x.approved_text.strip()
    out = one_sentence_problems(where, text) + frame.text_problems(where, text)
    out += [f"{where}: {p}" for p in typed_verdict_problems(text, frame.ledger)]
    kept = {k for k, _ in token_keys(text)}
    lost = [k for k, _ in token_keys(st.text) if k not in kept]
    if lost:
        out.append(f"{where}: keep every mark of the statement; {lost} are missing")
    said = style.strength_of(text)
    if ORDER.index(said) > ORDER.index(strength):
        out.append(f"{where}: “{said}” is stronger than this claim may be worded (“{strength}”)")
    elif st.type in INTERPRETIVE and said != strength:
        out.append(f"{where}: word this {st.type} with a claim verb of strength “{strength}”")
    if st.type in INTERPRETIVE and ";" in text:
        out.append(
            f"{where}: one claim under its verb, without a semicolon: the clause before a "
            "semicolon is said flat (“the results suggest that …, while …”)"
        )
    if st.type in INTERPRETIVE and said != "none" and style.negated_claim(text):
        out.append(
            f"{where}: say the strength once: “{style.negated_claim(text)}” under a claim verb "
            "reads as the analyses suggesting what they did not show; say what the data suggest "
            "about the subject (“neither … differed clearly”)"
        )
    words = own_words(qualifier)
    if words and len(words & style.stems(text)) < CONSEQUENCE_OVERLAP * len(words):
        out.append(f"{where}: carry the qualifier, in most of its words: “{qualifier}”")
    if st.type in INTERPRETIVE:
        if not x.negation.strip():
            out.append(f"{where}: give its negation, the claim turned into its opposite")
        else:
            turned = x.negation.strip()
            out += one_sentence_problems(f"{where} (negation)", turned)
            claim = own_words(st.text)
            if claim and len(claim & style.stems(turned)) < CONSEQUENCE_OVERLAP * len(claim):
                out.append(f"{where}: the negation turns this claim, in most of its words")
            if len(NEGATIVE.findall(turned)) == len(NEGATIVE.findall(text)):
                out.append(
                    f"{where}: the negation says the opposite: add a “not” the claim lacks, or "
                    "drop the one it has"
                )
    return out


def carried_qualifier(s: Statement, card: ToulminCard | None) -> str:
    """The qualifier a claim's sentence carries; a gap leaves its scope among the sources to
    code, which prints it with the number of studies."""
    q = (card.main_qualifier or card.qualifier) if card else ""
    return gap_qualifier(q) if s.type == "gap" else q


def approve(
    ctx: RunContext,
    frame: Frame,
    claims: dict[str, tuple[Statement, str, str]],
    editor: list[str] = (),
) -> tuple[dict[str, Approved], list[str]]:
    """The wording of each claim at its strength, with its qualifier, and the opposite of each
    conclusion and implication. A claim whose wording still breaks a rule keeps none: the paper
    then words it from its statement."""
    if not claims:
        return {}, []

    def problems(a: Approvals, _final: bool) -> list[str]:
        got = {x.statement_id: x for x in a.claims}
        out = [f"{sid}: word this claim" for sid in claims if sid not in got]
        for sid, (st, strength, qualifier) in claims.items():
            if sid in got:
                out += approval_problems(got[sid], st, strength, qualifier, frame)
        return out

    result, _ = ask(
        ctx,
        "approve",
        role="stage",
        system=APPROVE,
        task={
            "kind": "approve",
            "claims": [
                {
                    "statement_id": sid,
                    "type": st.type,
                    "statement": st.text,
                    "strength": strength,
                    "qualifier": qualifier,
                }
                for sid, (st, strength, qualifier) in claims.items()
            ],
            "ledger": ledger_lines(frame.evidence),
            **({"editor_comments": list(editor)} if editor else {}),
        },
        schema=Approvals,
        check=problems,
    )
    kept, left = {}, []
    for x in result.claims:
        if x.statement_id not in claims:
            continue
        st, strength, qualifier = claims[x.statement_id]
        broken = approval_problems(x, st, strength, qualifier, frame)
        if broken:
            left += broken
        else:
            kept[x.statement_id] = x
    return kept, left


#: Roles shown on their own, before the claims and what bears on them.
FRAMING = ("question", "gap", "hypothesis")
#: Roles an argument is built for: each is shown with its warrant, support and objections.
ARGUED = ("claim", "contribution", "reason")


def plan_view(plan: ArgumentPlan, shown) -> list[str]:
    """The plan as the researcher reviews it: each claim with the warrant that licenses it, what
    supports it and the objections to it with their responses, then the checks it must pass
    before the lock. Each part says whether the record states it or the run inferred it."""

    def line(item_id: str) -> str:
        i = plan.item(item_id)
        main = ", the paper's main claim" if item_id == plan.central else ""
        status = "" if i.status == "proposed" else f", {i.status} by {i.decided_by}"
        return f"`{item_id}` ({i.origin}{main}{status}): {shown(i.text)}"

    def into(target: str, kind: str) -> list[str]:
        return [r.source for r in plan.relations if r.target == target and r.kind == kind]

    out = ["", "## Argument plan", ""]
    out.append(
        "Parts marked “inferred” are the run's proposals: accept, reword or drop each one. The "
        "record itself is not changed."
    )
    out.append("")
    for role in FRAMING:
        out += [f"- {role}: {line(i.item_id)}" for i in plan.items if i.role == role]
    for role in ARGUED:
        for i in plan.items:
            if i.role != role:
                continue
            out.append(f"- {role}: {line(i.item_id)}")
            if i.status == "dropped":
                continue
            out += [f"  - warrant: {line(w)}" for w in into(i.item_id, "licenses")]
            support = into(i.item_id, "supports")
            if support:
                out.append(
                    "  - supported by: "
                    + ", ".join(
                        f"{x.split(':', 1)[1]} = {shown(plan.item(x).text)}"
                        if x.startswith("evidence:")
                        else f"`{x}`"
                        for x in support
                    )
                )
            for o in into(i.item_id, "challenges"):
                out.append(f"  - objection: {line(o)}")
                answers = [
                    r.target for r in plan.relations if r.source == o and r.kind == "addressed_by"
                ]
                out += [f"    - response: {line(a)}" for a in answers] or ["    - no response"]
    out += [f"- limitation: {line(i.item_id)}" for i in plan.items if i.role == "limitation"]
    if plan.refused:
        out += ["", "### Decisions not applied", ""]
        out += [f"- {r}" for r in plan.refused]
    out += ["", "### Checks", ""]
    for r in plan.report:
        mark = "pass" if r.passed else ("fails" if r.kind == "H" else "to look at")
        out.append(f"- {r.rule} ({mark})" + (f": {r.detail}" if r.detail else ""))
    return out


def run(ctx: RunContext, feedback: Feedback) -> StepResult:
    frame = frame_of(ctx, frozen=False)
    # A gap is open among the prior studies the paper read, and says how many.
    studies = len({s.key for s in frame.sources if s.card_id})
    graph = Graph.model_validate(ctx.read_json("graph", GRAPH))
    labels = grounded_labels(graph)
    ceiling = ceiling_of(ctx)
    cards = {c.claim_id: c for c in cards_of(ctx)}
    removed = {r["node_id"] for r in graph.removed}
    statements = []
    strength: dict[str, str] = {}
    rows = []
    for s in frame.statements.values():
        label = labels.get(s.statement_id)
        if s.status == "blocked" or s.statement_id in removed:
            label = "OUT"
        writable = s.status != "blocked" and (
            s.type not in CLAIM_TYPES or label == "IN" or s.type == "finding"
        )
        if not writable:
            continue
        statements.append({**s.model_dump(mode="json"), "label": label})
        if s.type in CLAIM_TYPES:
            strength[s.statement_id] = (
                allowed_strength(s, ceiling.strength) if label == "IN" else "none"
            )
            card = cards.get(s.statement_id)
            rows.append(
                {
                    "statement_id": s.statement_id,
                    "type": s.type,
                    "status": s.status,
                    "label": label,
                    "strength": strength[s.statement_id],
                    "qualifier": card.qualifier if card else "",
                    "carried": carried_qualifier(s, card),
                    "reconstructed_warrant": card.reconstructed if card else None,
                }
            )
    claims = {
        r["statement_id"]: (
            frame.statements[r["statement_id"]],
            r["strength"],
            r["carried"],
        )
        for r in rows
        if r["label"] == "IN"
    }
    approved, unapproved = approve(ctx, frame, claims, editor_comments(feedback, ctx))
    for entry in statements:
        x = approved.get(entry["statement_id"])
        if x is not None:
            entry["approved_text"] = x.approved_text.strip()
            if entry["type"] == "gap":
                entry["approved_text"] = scoped_gap(entry["approved_text"], studies)
            entry["approved_by"] = "agent"
            entry["negation"] = x.negation.strip() if entry["type"] in INTERPRETIVE else ""
    for r in rows:
        x = approved.get(r["statement_id"])
        r["approved_text"] = x.approved_text.strip() if x else ""
        if r["approved_text"] and r["type"] == "gap":
            r["approved_text"] = scoped_gap(r["approved_text"], studies)
        r["negation"] = x.negation.strip() if x and r["type"] in INTERPRETIVE else ""
    written = {x["statement_id"]: Statement.model_validate(x) for x in statements}
    exchanges = exchanges_of(ctx)
    known = grounds_of(frame) | {x.exchange_id for x in exchanges}
    plan = build_plan(
        f"AP-{ctx.run_id}",
        ctx.attempt,
        erp_snapshot(ctx),
        written,
        list(cards.values()),
        exchanges,
        graph,
        main_point(written, frame),
        set(frame.ledger),
        known,
        frame.cards,
    )
    rounds = feedback.load(ctx, PLAN_GATE) or []
    decisions = {k: Decision.model_validate(v) for r in rounds for k, v in r["decisions"].items()}
    by = {k: r["by"] for r in rounds for k in r["decisions"]}

    def check(item: PlanItem, d: Decision) -> list[str]:
        where = item.item_id
        sid = where.split(":", 1)[1]
        if item.role in ("claim", "contribution") and sid in claims:
            st, level, qualifier = claims[sid]
            old = next(e for e in statements if e["statement_id"] == sid)
            x = Approved(
                statement_id=sid,
                approved_text=d.text,
                negation=d.negation or old.get("negation", ""),
            )
            return approval_problems(x, st, level, qualifier, frame)
        out = one_sentence_problems(where, d.text) + frame.text_problems(where, d.text)
        kept = {k for k, _ in token_keys(d.text)}
        lost = [k for k, _ in token_keys(item.text) if k not in kept]
        if lost:
            out.append(f"{where}: keep every mark it has; {lost} are missing")
        return out

    gone: list[str] = []
    for item_id, d in decisions.items():
        gone += apply_decisions(plan, {item_id: d}, check, by[item_id])
    if plan.central in gone:
        rest = {k: v for k, v in written.items() if f"claim:{k}" not in gone}
        plan.central = f"claim:{main_point(rest, frame)}" if main_point(rest, frame) else None
    plan.report = plan_report(plan, graph, frame.cards, known)
    card = checkpoints.plan_scorecard(plan.report)
    checkpoints.evaluated(
        ctx, feedback, "P1", card, checkpoints.digest(plan.model_dump(mode="json"))
    )
    if ctx.mode == InteractionMode.auto:
        if card.h_failed:
            raise StepError(
                "CHECKPOINT_FAILED",
                "P1 (the argument plan) has hard rules failing, so it is not taken for the "
                f"researcher: {card.summary()}",
            )
        checkpoints.answered(ctx, feedback, "P1", "agent")
    # What the researcher decided reaches the paper: a dropped claim is not written, a reworded
    # one is stated in their words, and a reworded warrant is the card's.
    out_of_plan = {i.split(":", 1)[1] for i in gone}
    edited = {i.item_id.split(":", 1)[1]: i for i in plan.items if i.status == "edited"}
    statements = [e for e in statements if e["statement_id"] not in out_of_plan]
    rows = [r for r in rows if r["statement_id"] not in out_of_plan]
    for sid in out_of_plan:
        strength.pop(sid, None)
    for entry in [*statements, *rows]:
        item = edited.get(entry["statement_id"])
        if item is None or item.role == "warrant":
            continue
        if entry["type"] not in CLAIM_TYPES:
            entry["text"] = item.text
            continue
        entry["approved_text"] = (
            scoped_gap(item.text, studies) if entry["type"] == "gap" else item.text
        )
        entry["negation"] = decisions[item.item_id].negation or entry.get("negation", "")
    for entry in statements:
        if entry["statement_id"] in edited and entry["type"] in CLAIM_TYPES:
            entry["approved_by"] = "researcher"
    for item in plan.items:
        if item.role == "warrant" and item.status == "edited":
            sid = item.item_id.split(":", 1)[1]
            cards[sid] = cards[sid].model_copy(update={"warrant": item.text})
    dropped = [
        {
            "statement_id": s.statement_id,
            "type": s.type,
            "why": "dropped by the researcher at the lock"
            if s.statement_id in out_of_plan
            else s.blocked_reason or f"labelled {labels.get(s.statement_id, 'OUT')}",
        }
        for s in frame.statements.values()
        if s.statement_id not in {x["statement_id"] for x in statements}
    ]
    frozen = {
        "statements": statements,
        "strength": strength,
        "cards": [c.model_dump(mode="json") for c in cards.values()],
        "ceiling": ceiling.model_dump(mode="json"),
    }
    frozen["sha256"] = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
    labels_of = {k: k for k in frame.labels}

    def shown(text: str) -> str:
        return render(text, frame.ledger, labels_of, lambda keys: "(" + "; ".join(keys) + ")")

    view = ["# Claims to lock", "", f"The claim ceiling allows at most “{ceiling.strength}”.", ""]
    for r in rows:
        view.append(
            f"- **{r['statement_id']}** ({r['type']}, {r['status']}): {r['label']}, "
            f"at most “{r['strength']}”" + (f"; {shown(r['carried'])}" if r["carried"] else "")
        )
        carried = r["carried"].strip(" .").lower()
        conceded = [
            q
            for q in dict.fromkeys(q.strip(" .") for q in r["qualifier"].split("; "))
            if q and q.lower() != carried
        ]
        if conceded:
            view.append(f"  - Also conceded in the debate: {shown('; '.join(conceded))}")
        if r["approved_text"]:
            view.append(f"  - As the paper will state it: {shown(r['approved_text'])}")
        if r["negation"]:
            view.append(
                f"  - Its opposite: {shown(r['negation'])} If the opposite is obviously false or "
                "trivial, readers may think the claim is not worth an argument (The Craft of "
                "Research, 8.2.2)."
            )
    if dropped:
        view += ["", "## Not written", ""]
        view += [f"- **{d['statement_id']}** ({d['type']}): {d['why']}" for d in dropped]
    view += plan_view(plan, shown)
    stage_event(
        ctx,
        "claims_evaluated",
        {
            "in": sum(r["label"] == "IN" for r in rows),
            "out": sum(r["label"] == "OUT" for r in rows),
            "undec": sum(r["label"] == "UNDEC" for r in rows),
            "dropped": len(dropped),
        },
        summary=f"{sum(r['label'] == 'IN' for r in rows)} of {len(rows)} claims are IN; "
        f"{len(dropped)} not written",
    )
    return StepResult(
        gaps=[f"claim wording not approved: {p}" for p in unapproved],
        outputs={
            LABELS: {
                "labels": rows,
                "not_written": dropped,
                "ceiling": ceiling.model_dump(mode="json"),
            },
            FROZEN: frozen,
            ARGUMENT_PLAN: plan.model_dump(mode="json"),
            checkpoints.GATE_STATE: checkpoints.load_state(ctx, feedback),
            "Scorecard_P1.json": card.as_json(),
            CLAIMS_VIEW: "\n".join(view) + "\n",
        },
    )
