"""S07 Argument Evaluation (ASPIC+) & Validation: label every claim IN, OUT or UNDEC under
grounded semantics, set how strongly each may be worded, and freeze the graph. Only a claim that
is IN is written as a claim; a finding that is not IN is still reported, with no strength."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, ClassVar

from logos_contract import InteractionMode
from logos_engine import RunContext, StepResult
from pydantic import BaseModel

from logos_writing import checkpoints, craft, style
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
    RuleResult,
    apply_decisions,
    build_plan,
    plan_report,
)
from logos_writing.desk import editor_comments
from logos_writing.feedback import Feedback
from logos_writing.gapcheck import contradicted_gaps
from logos_writing.paper import (
    CONSEQUENCE_OVERLAP,
    Frame,
    foreign_verdict_problems,
    gap_qualifier,
    held_gaps,
    known_part,
    one_sentence_problems,
    own_words,
    readable_sources,
    reviewed_keys,
    scoped_gap,
    shared_verdict_problems,
    typed_verdict_problems,
    untested_use_problems,
)
from logos_writing.parallel import side_by_side
from logos_writing.prompts import APPROVE
from logos_writing.steps.bank_claims import BANK_CLAIMS_FILE, bank_view, person_choices, read_claims
from logos_writing.steps.common import (
    ARGUMENT_PLAN,
    CLAIMS_VIEW,
    FROZEN,
    GRAPH,
    LABELS,
    LIMIT_PLAN,
    all_sources,
    ask,
    ceiling_of,
    erp_snapshot,
    frame_of,
    ledger_lines,
    package_of,
    reading_lines,
    research_decision,
    reworded_in,
    stage_event,
)
from logos_writing.steps.debate import exchanges_of, grounds_of, unargued
from logos_writing.steps.toulmin import cards_of
from logos_writing.story import main_point
from logos_writing.structure import IMPLICATION_LAST, left_open
from logos_writing.studies import HYPOTHESIS
from logos_writing.tokens import TOKEN as TOKEN_TEXT
from logos_writing.tokens import render, token_keys

#: Where the researcher's decisions on the argument plan are kept between passes.
PLAN_GATE = "plan_decisions"
#: The feedback key of the claims taken in the researcher's words: each with those words and the
#: qualifier they were held to.
TAKEN = "plan_taken"
#: Claim strengths, weakest first.
ORDER = ["none", "suggest", "indicate", "show"]
#: Claims that reach past the data: worded at their strength exactly, and tested by their
#: opposite (8.2.2).
INTERPRETIVE = ("conclusion", "implication")


_VERDICT = (
    rf"{HYPOTHESIS}(?:(?:,\s*|,?\s+and\s+){HYPOTHESIS})*\s+(?:was|were)\s+"
    rf"\{{\{{{HYPOTHESIS}\.verdict\}}\}}"
)
#: A clause that only prints verdicts by their marks: the record's decisions, said flat after
#: the claim they follow ("…; H1 was {{H1.verdict}}, whereas H2 and H4 were {{H2.verdict}}").
RECORDED_VERDICT = re.compile(
    rf"^\s*{_VERDICT}(?:\s*,?\s*(?:,|while|whereas|and)\s+{_VERDICT})*\.?\s*$"
)
#: A word that turns a claim into its opposite.
NEGATIVE = re.compile(r"\b(?:not|no|never|neither|nor|none|cannot)\b|n't\b", re.I)


class Approved(BaseModel):
    statement_id: str
    approved_text: str
    negation: str = ""


class Approvals(BaseModel):
    ENTRIES: ClassVar = ("claims", "statement_id")

    claims: list[Approved]


def said_twice(text: str, shared: set[str]) -> list[str]:
    """The words of ``shared`` (stems the qualifier and the claim both hold) that the wording says
    more than once: joined, the qualifier and the claim say the shared thing once ("as a
    retrospective benchmark …, the results suggest using … as a benchmark" says it twice)."""
    seen: dict[str, list[str]] = {}
    for word in re.findall(r"[A-Za-z][A-Za-z-]*", style.plain(TOKEN_TEXT.sub(" ", text))):
        stem = next(iter(style.stems(word)), None)
        if stem in shared:
            seen.setdefault(stem, []).append(word.lower())
    return [ws[0] for ws in seen.values() if len(ws) > 1]


def qualifier_first(text: str, qualifier: str) -> str:
    """The opening phrase of a claim's wording when it is the qualifier, set before the claim
    it bounds ("For the evaluated months, the results indicate …"); "" when the sentence opens
    on the claim. A claim that opens on its scope makes every sentence that says it open alike."""
    words = own_words(qualifier)
    body = style.plain(TOKEN_TEXT.sub(" ", text)).strip()
    if not words or "," not in body:
        return ""
    head = body.split(",", 1)[0]
    if not craft.LEAD_IN.match(head):
        return ""
    return head if len(words & style.stems(head)) >= CONSEQUENCE_OVERLAP * len(words) else ""


def approval_problems(
    x: Approved, st: Statement, strength: str, qualifier: str, frame: Frame
) -> list[str]:
    """Why a claim's wording cannot be approved as it stands."""
    where = st.statement_id
    text = x.approved_text.strip()
    # A comparison states its source's figures as the source gives them, here as where it was
    # first worded: an approval that forbade them took them out of the claim to lock.
    out = one_sentence_problems(where, text) + frame.text_problems(
        where, text, statements=[st.statement_id]
    )
    out += [f"{where}: {p}" for p in typed_verdict_problems(text, frame.ledger)]
    out += [f"{where}: {p}" for p in shared_verdict_problems(text, frame.ledger)]
    out += [f"{where}: {p}" for p in foreign_verdict_problems(text, frame)]
    kept = {k for k, _ in token_keys(text)}
    lost = [k for k, _ in token_keys(st.text) if k not in kept]
    if lost:
        out.append(f"{where}: keep every mark of the statement; {lost} are missing")
    said = style.strength_of(text)
    if ORDER.index(said) > ORDER.index(strength):
        out.append(f"{where}: “{said}” is stronger than this claim may be worded (“{strength}”)")
    elif st.type in INTERPRETIVE and said != strength:
        out.append(f"{where}: word this {st.type} with a claim verb of strength “{strength}”")
    clauses = [c.strip() for c in text.split(";") if not RECORDED_VERDICT.match(c)]
    if st.type in INTERPRETIVE and len(clauses) > 1:
        flat = next((c for c in clauses if style.strength_of(c) == "none"), clauses[-1])
        out.append(
            f"{where}: one claim under its verb: “{flat}” is said flat, outside the claim verb, "
            "across a semicolon; join it under the verb (“the results suggest that …, whereas "
            "…”). Only a verdict printed by its mark may follow a semicolon (“…; H1 was "
            "{{H1.verdict}}”)"
        )
    if st.type in INTERPRETIVE and said != "none" and style.negated_claim(text):
        out.append(
            f"{where}: say the strength once: “{style.negated_claim(text)}” under a claim verb "
            "reads as the analyses suggesting what they did not show; say what the data suggest "
            "about the subject (“neither … differed clearly”), and a limit without a claim verb "
            "(“…, although performance in later periods was not tested”)"
        )
    # The implication is the last thing the Discussion says, which ends on what was learned:
    # its words are held to it there, so it may not leave a question open.
    if st.type == "implication" and left_open(text):
        out.append(f"{where}: “{left_open(text)}” {IMPLICATION_LAST}")
    if st.type == "implication":
        out += [f"{where}: {p}" for p in untested_use_problems(text, frame.statements)]
    if st.type == "conclusion":
        # The wording approved is held to the rules its statement was: the approval added the
        # tail "…, answering affirmatively whether …" the statement's rules forbid.
        from logos_writing.steps.axis import open_in_conclusion_problems

        out += [f"{where}: {p}" for p in open_in_conclusion_problems(text)]
    words = own_words(qualifier)
    if words and len(words & style.stems(text)) < CONSEQUENCE_OVERLAP * len(words):
        out.append(f"{where}: carry the qualifier, in most of its words: “{qualifier}”")
    if head := qualifier_first(text, qualifier):
        out.append(
            f"{where}: the qualifier opens the sentence (“{head}”): put it after what it bounds, "
            "after the claim or at the end of the clause it limits (“the results indicate that B "
            "had a lower error than A, …, within the evaluated months”), so the sentence opens on "
            "what the claim is about"
        )
    # A conclusion or an implication is worded with its qualifier set before it: the two say a
    # thing they share once. The names the paper calls things by (a metric, a key term, a
    # treatment the study compares) may stand in both: what is said twice is a limit, never a
    # name. At this step the key terms are not chosen yet: "logistic", in the name of every
    # model compared, sent the wording back (COIL run 52a0fa62).
    spec = frame.evidence.pkg.protocol.specification
    called = [*(m.name for m in spec.metrics), *(t.name for t in spec.treatments)]
    names = own_words(" ".join([*frame.key_terms, *called]))
    shared = (words & own_words(st.text)) - names if st.type in INTERPRETIVE else set()
    twice = said_twice(text, shared)
    if twice:
        out.append(
            f"{where}: {', '.join(f'“{w}”' for w in twice)} is said by both the qualifier and the "
            "claim: say it once, where it limits the claim, and keep the rest of each"
        )
    # A gap says what the cited studies found before what they leave open (16.2-16.3).
    known = known_part(st.text) if st.type == "gap" else ""
    found = own_words(known)
    if found and (len(found & style.stems(known_part(text))) < CONSEQUENCE_OVERLAP * len(found)):
        out.append(
            f"{where}: keep what the cited studies found, in most of its words, before what is "
            f"not known (“{known}; it is not known whether …”); the qualifier limits what is not "
            "known"
        )
    if st.type in INTERPRETIVE:
        if not x.negation.strip():
            out.append(f"{where}: give its negation, the claim turned into its opposite")
        else:
            turned = x.negation.strip()
            out += one_sentence_problems(f"{where} (negation)", turned)
            # the negation turns the statement or the wording being approved (I16: a researcher's
            # rewording of C1 was refused until its negation kept the statement's old words)
            claims = [c for c in (own_words(st.text), own_words(text)) if c]
            if claims and all(
                len(c & style.stems(turned)) < CONSEQUENCE_OVERLAP * len(c) for c in claims
            ):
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
    if s.type == "comparison":
        # A comparison sets two results side by side; how far each holds is said by its own
        # claim. Carried as a tail, its qualifier printed "…, as a juxtaposition of reported
        # results" in the paper (the stored run).
        return ""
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
    if plan.refused:
        # First, where the researcher reads it: a change they sent that was not taken, with why.
        # Under the checks at the end it went unread, and the same change was sent again.
        out += ["### Your changes that were not applied", ""]
        out += [f"- {r}" for r in plan.refused]
        out += ["", "Each part named above keeps its words from before your change.", ""]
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
    out += ["", "### Checks", ""]
    for r in plan.report:
        mark = "pass" if r.passed else ("fails" if r.kind == "H" else "to look at")
        out.append(f"- {r.rule} ({mark})" + (f": {r.detail}" if r.detail else ""))
    return out


def inconsistencies(ctx: RunContext, pkg, statements: list[dict], claims: Any = None) -> list[str]:
    """Where the claims to lock disagree with what the record and the stage found, each with its
    ground: a claim of a kind the question asks that no confirmatory analysis answers (the kind
    each claim makes is the bank's reading of it, ``claims``), what of the reading of the question
    a second reader did not bear out, a threat the bank approved that applies with no full check
    and no place in the plan, and one the record cannot say applies. Shown at the lock, before the
    researcher approves."""
    from logos_writing.evidence import question_scope
    from logos_writing.question_reading import QUESTION_TABLE, unanswered, unsettled
    from logos_writing.steps.axis import THREAT_TABLE
    from logos_writing.threat_reading import stated_in, unchecked, undecided

    out = []
    kept = [e for e in statements if e.get("label") != "OUT"]
    reading = (
        ctx.read_json("data_report", QUESTION_TABLE)
        if ctx.exists("data_report", QUESTION_TABLE)
        else None
    )
    missing = {k["claim_type"]: k for k in unanswered(reading)}
    scope = question_scope(pkg, reading)
    explored = bool(scope and scope.requires)
    kinds = {
        c.statement_id: c.claim_type.value for c in (claims.claims if claims is not None else [])
    }
    out += [
        f"{e['statement_id']} makes a {missing[kinds[e['statement_id']]]['name']}, which no "
        "confirmatory analysis of the record answers"
        + (": only analyses added after the lock address it, as exploratory" if explored else "")
        for e in kept
        if e["type"] in ("conclusion", "implication") and kinds.get(e["statement_id"]) in missing
    ]
    out += [f"the reading of the question is unsettled: {u}" for u in unsettled(reading)]
    if ctx.exists("axis", THREAT_TABLE):
        held = {e["statement_id"] for e in kept}
        table = ctx.read_json("axis", THREAT_TABLE).get("threats") or []
        out += [
            f"the threat '{t['name']}' applies ({t['ground']}) and no check of the record tests "
            "it fully, but the plan states it nowhere"
            for t in unchecked(table)
            if t["status"] == "approved" and stated_in(t) not in held
        ]
        # An approved threat the record cannot say applies is the researcher's to decide.
        out += [
            f"the record does not say whether the threat '{t['name']}' applies ({t['why']}): "
            f"decide whether the paper states it; {t['mitigation']}"
            for t in undecided(table)
            if t["status"] == "approved"
        ]
    return out


def weigh(
    ctx: RunContext, statements: list[dict], cards: dict, frame, comments: list = ()
) -> tuple[list[dict], list[str]]:
    """The weighing of the limitations and the limits that change no claim (``weigh_limits``).
    ``comments``: the researcher's comments at the claims lock; a limit they name stays in the
    Limitations."""
    from logos_writing.limit_weighing import weigh_limits

    return weigh_limits(
        ask,
        ctx,
        statements,
        cards,
        reading_lines(frame.evidence),
        threat_rows(ctx),
        comments,
        together=lambda jobs: side_by_side(ctx, jobs),
    )


def place_limits(
    ctx: RunContext, weights: list[dict], minor: list[str]
) -> tuple[list[dict], list[str], dict | None]:
    """The weighing of the limitations, the limits that go to the supplementary table, and the
    researcher's decision on the split (none when no limit changes no claim: ``minor``)."""
    from logos_engine.context import AskOption, OptionFact

    from logos_writing.limit_weighing import ASIDE_TABLE

    if not minor:
        return weights, [], None
    stated = [w["statement"] for w in weights if w["statement"] not in minor]
    facts = [
        OptionFact(
            name="limitations that could change a claim",
            value=len(stated),
            ref=", ".join(stated),
        ),
        OptionFact(
            name="limitations weighed as changing none, a second reader agreeing",
            value=len(minor),
            ref=", ".join(minor),
        ),
    ]
    decided = research_decision(
        ctx,
        "D-limits-place",
        "Which limitations should the Limitations section discuss, and which go to the "
        "supplementary table?",
        [
            AskOption(
                id="weighed",
                label=f"Discuss the {len(stated)} that could change a claim; list the "
                f"{len(minor)} that change none in {ASIDE_TABLE}, each with why",
                description="The Limitations discuss "
                + ", ".join(stated)
                + f"; {ASIDE_TABLE} lists "
                + ", ".join(minor),
                source_refs=minor,
                facts=facts,
            ),
            AskOption(
                id="all",
                label=f"Discuss all {len(weights)} in the Limitations",
                description="Every limitation gets its place in the Limitations section",
                facts=facts,
            ),
        ],
        "weighed",
        "a reader meets first the limits that could change the conclusions; a limit that changes "
        "none keeps its place, with why, in the table",
    )
    return weights, (minor if decided["answer"] == "weighed" else []), decided


def threat_rows(ctx: RunContext) -> list[dict]:
    """The threats to validity as the statements step read them, for the lock to show."""
    from logos_writing.steps.axis import THREAT_TABLE

    if not ctx.exists("axis", THREAT_TABLE):
        return []
    return ctx.read_json("axis", THREAT_TABLE).get("threats") or []


def run(ctx: RunContext, feedback: Feedback) -> StepResult:
    frame = frame_of(ctx, frozen=False)
    # A gap is open among the prior studies the paper read, and says how many.
    studies = len(reviewed_keys(frame))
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
        readable_sources(frame),
        held_gaps(frame),
    )
    rounds = feedback.load(ctx, PLAN_GATE) or []
    decisions = {k: Decision.model_validate(v) for r in rounds for k, v in r["decisions"].items()}
    by = {k: r["by"] for r in rounds for k in r["decisions"]}
    taken: dict[str, dict[str, str]] = dict(feedback.load(ctx, TAKEN) or {})

    def check(item: PlanItem, d: Decision) -> list[str]:
        where = item.item_id
        sid = where.split(":", 1)[1]
        if item.role in ("claim", "contribution") and sid in claims:
            st, level, qualifier = claims[sid]
            # Words already taken keep the qualifier they were held to: the debate that argues
            # them again may word its concession another way, and the researcher's words were
            # then dropped for not saying it, unseen (COIL run 31aa998e). What it concedes now
            # stays on the claim's card.
            if (held := taken.get(sid)) and held["text"] == d.text:
                qualifier = held["qualifier"]
            old = next(e for e in statements if e["statement_id"] == sid)
            x = Approved(
                statement_id=sid,
                approved_text=d.text,
                negation=d.negation or old.get("negation", ""),
            )
            found = approval_problems(x, st, level, qualifier, frame)
            if not found:
                taken[sid] = {"text": d.text, "qualifier": qualifier}
            return found
        out = one_sentence_problems(where, d.text) + frame.text_problems(
            where, d.text, statements=[sid]
        )
        kept = {k for k, _ in token_keys(d.text)}
        lost = [k for k, _ in token_keys(item.text) if k not in kept]
        if lost:
            out.append(f"{where}: keep every mark it has; {lost} are missing")
        return out

    gone: list[str] = []
    for item_id, d in decisions.items():
        if d.bank_only():
            continue
        gone += apply_decisions(plan, {item_id: d}, check, by[item_id])
    if taken:
        feedback.save(ctx, TAKEN, taken)
    # Words the plan has just taken are argued before the claims are read and shown again: the
    # lock would only be asked to pass them on (COIL run fef1934e: 2.8 minutes and one more
    # question between the rewording and the debate). Words it refused are shown at once.
    if not plan.refused and ctx.passes_left("debate"):
        view = plan.model_dump(mode="json")
        if unargued(ctx, reworded_in(view["items"])):
            return StepResult(next="debate", outputs={ARGUMENT_PLAN: view})
    if plan.central in gone:
        rest = {k: v for k, v in written.items() if f"claim:{k}" not in gone}
        plan.central = f"claim:{main_point(rest, frame)}" if main_point(rest, frame) else None
    plan.report = plan_report(
        plan, graph, frame.cards, known, readable_sources(frame), held_gaps(frame)
    )
    # With a bank snapshot, each claim to lock is read against the bank's matrix: advice beside
    # the ceiling, which still decides (logos spec 11, WB-505).
    dropped_ids = {i.split(":", 1)[1] for i in gone}
    supports: dict[str, list[str]] = {}
    for r in plan.relations:
        if r.kind == "supports" and r.status != "dropped":
            supports.setdefault(r.target.split(":", 1)[1], []).append(r.source.split(":", 1)[1])
    # the level each claim may be worded at, before the researcher's drops are taken out of it
    ceilings = dict(strength)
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
        if (sid := entry["statement_id"]) in taken and sid in cards:
            held = taken[sid]["qualifier"]
            cards[sid] = cards[sid].model_copy(update={"main_qualifier": held})
            if "carried" in entry:
                entry["carried"] = held
        entry["approved_text"] = (
            scoped_gap(item.text, studies) if entry["type"] == "gap" else item.text
        )
        # the drafted words are gone: a section given both wrote the old ones (I16 run 5: the
        # contracts framed C1 "as compatible with the findings", its drafted words)
        entry["text"] = entry["approved_text"]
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
    # Each gap is read against the sentences of the sources the paper read: one they already
    # answer is a citation that says what its sources do not, so the lock sends it back.
    gap_texts = {
        e["statement_id"]: e.get("approved_text") or e["text"]
        for e in statements
        if e["type"] == "gap" and e.get("label") != "OUT"
    }
    # The claims against the bank's matrix, the gaps against the sources and the limitations
    # against the claims: none reads another's answer, so the three are read at once.
    read, answered, weighed = side_by_side(
        ctx,
        [
            lambda: read_claims(
                ctx,
                frame.evidence,
                written,
                plan.central.split(":", 1)[1] if plan.central else None,
                supports,
                ceilings,
                person_choices(decisions, by),
                "agent" if ctx.mode == InteractionMode.auto else "researcher at the lock",
                {sid for sid in claims if sid not in dropped_ids},
            ),
            lambda: contradicted_gaps(ask, ctx, gap_texts, all_sources(ctx)) if gap_texts else [],
            lambda: weigh(ctx, statements, cards, frame, feedback.load(ctx, "lock_claims") or []),
        ],
    )
    if read is not None:
        plan.report.append(
            RuleResult(
                rule="bank-claims-complete",
                kind="M",
                passed=not read.open,
                detail="; ".join(read.open),
            )
        )
    card = checkpoints.plan_scorecard(plan.report)
    checkpoints.evaluated(
        ctx, feedback, "P1", card, checkpoints.digest(plan.model_dump(mode="json"))
    )
    if ctx.mode == InteractionMode.auto:
        # the agent takes the plan with a failing hard rule kept as a limit, as the researcher
        # keeps one; a written section still stops on its own
        checkpoints.answered(ctx, feedback, "P1", "agent", keep_failing=True)
    inconsistent = inconsistencies(ctx, package_of(ctx), statements, read)
    # Each limitation weighed by whether it could change a claim: those that change none go to a
    # supplementary table, with why, as the researcher approves; the rest are the Limitations.
    weights, aside, placed = place_limits(ctx, *weighed)
    aside_entries = [
        {**e, "weight": next(w for w in weights if w["statement"] == e["statement_id"])}
        for e in statements
        if e["statement_id"] in aside
    ]
    statements = [e for e in statements if e["statement_id"] not in aside]
    frozen = {
        "statements": statements,
        "strength": strength,
        "cards": [c.model_dump(mode="json") for c in cards.values()],
        "ceiling": ceiling.model_dump(mode="json"),
        **({"aside": aside_entries} if aside_entries else {}),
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
    if read is not None:
        view += bank_view(read)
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
                "answered_gaps": answered,
                "inconsistent": inconsistent,
                "threats": threat_rows(ctx),
                "refused": list(plan.refused),
                "plan_fails": [
                    f"{r.rule}: {r.note}" for r in card.rows if r.kind == "H" and not r.passed
                ],
                "aside_limits": [
                    {"statement_id": e["statement_id"], "why": e["weight"]["why"]}
                    for e in aside_entries
                ],
            },
            FROZEN: frozen,
            LIMIT_PLAN: {"weights": weights, "aside": aside, "decision": placed},
            ARGUMENT_PLAN: plan.model_dump(mode="json"),
            checkpoints.GATE_STATE: checkpoints.load_state(ctx, feedback),
            "Scorecard_P1.json": card.as_json(),
            CLAIMS_VIEW: "\n".join(view) + "\n",
            **({BANK_CLAIMS_FILE: read.model_dump(mode="json")} if read is not None else {}),
        },
    )
