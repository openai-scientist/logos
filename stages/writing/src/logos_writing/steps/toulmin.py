"""S05 Toulmin Decomposition: each argued claim in six parts, every part tied to the rulings it
came from. A warrant no verified source states is drawn as reconstructed, never quoted."""

from __future__ import annotations

import re

from logos_contract import InteractionMode
from logos_engine import AskOption, RunContext, StepResult
from pydantic import BaseModel, Field

from logos_writing.argument import (
    CLAIM_TYPES,
    WARRANTED,
    BackingKind,
    Concession,
    Exchange,
    Statement,
    ToulminCard,
)
from logos_writing.paper import (
    adds_nothing,
    measure_only_problems,
    own_words,
    qualifier_problems,
    rerun_scope_problems,
    resample_unit_problems,
)
from logos_writing.prompts import TOULMIN
from logos_writing.sources import Source, names_source
from logos_writing.steps.common import (
    TOULMIN as CARDS,
)
from logos_writing.steps.common import (
    ask,
    frame_of,
    in_researcher_words,
    ledger_lines,
    sources_brief,
    stage_event,
    statements_brief,
)
from logos_writing.steps.debate import exchanges_of, grounds_of
from logos_writing.verbalize import works_of


class CardOut(BaseModel):
    claim_id: str
    data: list[str] = Field(min_length=1)
    warrant: str = Field(min_length=1)
    warrant_source: str | None = None
    backing: list[str] = Field(default_factory=list)
    qualifier: str = Field(min_length=1)
    rebuttals: list[str] = Field(default_factory=list)
    from_exchanges: list[str] = Field(default_factory=list)


class CardsOut(BaseModel):
    cards: list[CardOut]


#: The claims that rest on sources of prior work: their backing is the sources the model names.
SOURCED = ("gap", "background", "comparison")
#: The largest share of a conclusion's warrant, in content words, that the warrants of the
#: findings it is drawn from may already say: past it, the conclusion repeats its findings'
#: inference instead of going one step past them.
WARRANT_SHARED = 0.5


def merge_concessions(
    claim: str, main: str, conceded: list[Exchange]
) -> tuple[list[Concession], str]:
    """The concessions of one claim, each limit once: a concession whose content words an earlier
    one holds already is merged into it. Returns them, and the qualifier the card prints: its own
    scope, then each concession that the claim and its scope do not carry already."""
    out: list[Concession] = []
    for x in conceded:
        if not x.qualifier:
            continue
        head = next((c for c in out if adds_nothing(x.qualifier, c.qualifier)), None)
        if head is not None:
            head.merged.append(x.exchange_id)
        else:
            out.append(Concession(exchange_id=x.exchange_id, qualifier=x.qualifier))
    scope = f"{claim} {main}"
    stacked = [c.qualifier for c in out if not adds_nothing(c.qualifier, scope)]
    return out, "; ".join([main, *(q for q in stacked if q not in main)])


def backing_of(
    claim: Statement,
    statements: dict[str, Statement],
    pkg,
    sources: list[Source],
    given: dict[str, BackingKind],
    seen: frozenset[str] = frozenset(),
) -> dict[str, BackingKind]:
    """What backs a claim's warrant, from the record (The Craft of Research, 11.6): for a finding,
    the protocol locked before the first run, the checks of its analyses the record found met
    and the verified sources of the methods it names for them; a conclusion or an implication
    takes the backing of the statements it is drawn from; a claim on prior work keeps the
    verified sources it was given (``given``)."""
    if claim.type in SOURCED:
        return dict(given)
    if claim.type in WARRANTED:
        out: dict[str, BackingKind] = {}
        for x in claim.links_from:
            st = statements.get(x)
            if st is not None and x not in seen and st.type in ("finding", *WARRANTED):
                out |= backing_of(st, statements, pkg, sources, {}, seen | {claim.statement_id})
        return out
    analyses = [a for a in pkg.analyses() if a.analysis_id in claim.analysis_ids]
    if not analyses:
        return dict(given)
    out = {}
    planned = {a.analysis_id for a in pkg.protocol.specification.analyses}
    if pkg.protocol.lock is not None and all(a.analysis_id in planned for a in analyses):
        out["lock"] = "lock"
    for c in pkg.results.checks:
        if c.analysis_id in claim.analysis_ids and c.status == "met":
            out[c.check_id] = "check"
    for a in analyses:
        for s in sources:
            if (
                a.reference
                and s.key
                and any(names_source(work, s) for work in works_of(a.reference))
            ):
                out[s.key] = "method"
    return out


def drawn_from_problems(where: str, claim: Statement, data: list[str], ledger) -> list[str]:
    """A conclusion or an implication rests on the statements it is drawn from, never on the
    values those statements rest on: the conclusion goes a step past its findings, and the graph
    draws that step from finding to conclusion."""
    stray = [d for d in data if d not in claim.links_from]
    if not stray:
        return []
    values = [d for d in stray if d in ledger]
    return [
        f"{where}: the data of a {claim.type} are the statements it is drawn from "
        f"({', '.join(claim.links_from)}), not "
        + (f"the values they rest on ({', '.join(values)})" if values else ", ".join(stray))
    ]


def repeated_warrant_problems(
    where: str, warrant: str, findings: list[str], warrants: dict[str, str]
) -> list[str]:
    """A conclusion's warrant says why findings like its own answer the research question; one
    that shares most of its content words with its findings' warrants says again why the values
    show the findings."""
    words = own_words(warrant)
    theirs = own_words(" ".join(warrants.get(f, "") for f in findings))
    shared = words & theirs
    if not words or len(shared) <= WARRANT_SHARED * len(words):
        return []
    return [
        f"{where}: the warrant shares {len(shared)} of its {len(words)} content words with the "
        f"warrants of {', '.join(findings)}: a conclusion goes one step past its findings, so its "
        "warrant says why such findings answer the research question, not again why the values "
        "show them"
    ]


def claim_threats(ctx: RunContext, statements: dict, sid: str) -> list[dict]:
    """The threats that apply and no check tests fully that bear on a claim: on the hypotheses of
    the findings it is, or is drawn from."""
    from logos_writing.steps.axis import THREAT_TABLE
    from logos_writing.threat_reading import bearing

    if not ctx.exists("axis", THREAT_TABLE):
        return []
    table = ctx.read_json("axis", THREAT_TABLE).get("threats") or []
    hypotheses: set[str] = set()
    seen: set[str] = set()
    todo = [sid]
    while todo:
        x = todo.pop()
        st = statements.get(x)
        if x in seen or st is None:
            continue
        seen.add(x)
        if st.type == "finding" and st.hypothesis_id:
            hypotheses.add(st.hypothesis_id)
        todo += list(st.links_from or [])
    return bearing(table, hypotheses) if hypotheses else []


def threat_rebuttals(threats: list[dict], said: list[str]) -> list[str]:
    """A rebuttal for each threat the card's rebuttals do not name: the claim fails if it holds."""
    told = " ".join(said).lower()
    out = []
    for t in threats:
        if t["name"].lower() in told:
            continue
        direction = (t.get("direction") or "").strip().rstrip(".")
        out.append(
            f"{t['name']}: "
            + (
                f"if it holds, {direction[0].lower()}{direction[1:]}"
                if direction and direction.lower() != "unknown"
                else "it applies, and no check of the record rules it out"
            )
        )
    return out


def run(ctx: RunContext) -> StepResult:
    frame = frame_of(ctx, frozen=False)
    frame.statements = in_researcher_words(ctx, frame.statements)
    exchanges = exchanges_of(ctx)
    claims = {
        s.statement_id: s
        for s in frame.statements.values()
        if s.type in CLAIM_TYPES and s.status not in ("blocked", "deferred")
    }
    pkg = frame.evidence.pkg
    backing_ids = set(frame.keys) | {c.check_id for c in pkg.results.checks} | {"lock"}
    valid = grounds_of(frame)
    weighty = {x.claim_id: [] for x in exchanges}
    for x in exchanges:
        if x.outcome in ("conceded", "upheld"):
            weighty[x.claim_id].append(x.exchange_id)

    def check(out: CardsOut, final: bool) -> list[str]:
        problems = []
        given = [c.claim_id for c in out.cards]
        missing = [c for c in claims if c not in given]
        if missing:
            problems.append(f"draw a card for every argued claim: missing {missing}")
        for c in out.cards:
            where = f"card {c.claim_id}"
            if c.claim_id in c.data:
                problems.append(f"{where}: a claim is not its own data")
            # A gap, a background statement or a comparison rests on the sources that show it.
            cites = (
                set(frame.keys)
                if claims.get(c.claim_id) and claims[c.claim_id].type in SOURCED
                else set()
            )
            claim_st = claims.get(c.claim_id)
            if claim_st is not None and claim_st.type in WARRANTED:
                problems += drawn_from_problems(where, claim_st, c.data, frame.ledger)
            if claim_st is not None and claim_st.type == "conclusion":
                findings = [
                    x
                    for x in claim_st.links_from
                    if x in frame.statements and frame.statements[x].type == "finding"
                ]
                problems += repeated_warrant_problems(
                    where, c.warrant, findings, {d.claim_id: d.warrant for d in out.cards}
                )
            bad = [
                d
                for d in c.data
                if d not in frame.ledger and d not in frame.statements and d not in cites
            ]
            if bad:
                problems.append(
                    f"{where}: data {bad} are not ledger keys, statements"
                    + (" or verified source keys" if cites else "")
                )
            # A limitation is a condition under which the claim fails, never ground it rests on.
            limits = [
                d
                for d in c.data
                if d in frame.statements and frame.statements[d].type == "limitation"
            ]
            if limits:
                problems.append(
                    f"{where}: data {limits} are limitations: a limitation is a condition under "
                    "which the claim fails, not what it rests on; say it among the rebuttals"
                )
            # A hypothesis is what the data test, never evidence for a claim.
            tested = [
                d
                for d in c.data
                if d in frame.statements and frame.statements[d].type == "hypothesis"
            ]
            if tested:
                problems.append(
                    f"{where}: data {tested} are hypotheses: a hypothesis is what the data test, "
                    "never what a claim rests on; give the ledger keys of its test (its verdict, "
                    "estimate and interval)"
                )
            bad = [b for b in c.backing if b not in backing_ids]
            if bad:
                problems.append(f"{where}: backing {bad} are not sources, checks or the lock")
            if c.warrant_source and c.warrant_source not in frame.keys:
                problems.append(
                    f"{where}: warrant_source {c.warrant_source} is not a verified source"
                )
            unnamed = [x for x in weighty.get(c.claim_id, []) if x not in c.from_exchanges]
            if unnamed:
                problems.append(f"{where}: name the exchanges it answers: {unnamed}")
            problems += warrant_problems(where, c.warrant, frame)
            problems += frame.text_problems(where, c.qualifier)
            problems += qualifier_problems(where, c.qualifier, carried=True)
            problems += measure_only_problems(where, c.qualifier, frame)
            if c.claim_id in frame.statements:
                claim = frame.statements[c.claim_id].text
                problems += rerun_scope_problems(where, c.qualifier, claim, frame)
                # The qualifier is said with the claim's values: it names their resampling unit.
                problems += [
                    f"{where}: {p}" for p in resample_unit_problems(f"{claim} {c.qualifier}", frame)
                ]
        return problems

    # The threats that apply to each claim, with no check testing them fully: a claim fails under
    # them, so each is among its rebuttals.
    threats = {sid: claim_threats(ctx, frame.statements, sid) for sid in claims}
    out, left = ask(
        ctx,
        "toulmin",
        role="stage",
        system=TOULMIN,
        task={
            "kind": "toulmin",
            "claims": statements_brief(claims),
            "exchanges": [x.model_dump(mode="json") for x in exchanges],
            "statements": statements_brief(frame.statements),
            "ledger": ledger_lines(frame.evidence),
            "sources": sources_brief(frame.sources),
            "threats": [
                {
                    "claim_id": sid,
                    "threats": [
                        {k: t.get(k) for k in ("name", "mechanism", "direction", "coverage")}
                        for t in found
                    ],
                }
                for sid, found in threats.items()
                if found
            ],
        },
        schema=CardsOut,
        check=check,
    )
    cards = []
    for c in out.cards:
        if c.claim_id not in claims:
            continue
        claim = claims[c.claim_id]
        mine = [x for x in exchanges if x.claim_id == c.claim_id]
        # Every concession qualifies the claim, in the record's own words, each limit once.
        concessions, qualifier = merge_concessions(
            claim.text, c.qualifier, [x for x in mine if x.outcome == "conceded"]
        )
        # A challenge to the warrant's form (``warrant_*``: does the warrant cover the reason,
        # is it the field's kind) questions this argument, not the study: upheld, it weakens the
        # qualifier, and is no condition of the world the claim fails under (C01 v5's
        # Limitations printed "formal warrant coverage cannot be assessed").
        form = {x.challenge for x in mine if x.cq_id.startswith("warrant_")}
        rebuttals = [r for r in c.rebuttals if r not in form] + [
            x.challenge
            for x in mine
            if x.outcome == "upheld"
            and not x.cq_id.startswith("warrant_")
            and x.challenge not in c.rebuttals
        ]
        rebuttals += threat_rebuttals(threats.get(c.claim_id, []), rebuttals)
        source = c.warrant_source if c.warrant_source in frame.keys else None
        given: dict[str, BackingKind] = {
            b: "lock" if b == "lock" else "source" if b in frame.keys else "check"
            for b in c.backing
            if b in backing_ids
        }
        backing = backing_of(claim, frame.statements, pkg, frame.sources, given)
        # A conclusion, an implication and a comparison rest on the statements they are drawn
        # from (a comparison also on its source, which the graph adds); other claims on their
        # data, a source among them being a source node of the graph, not a value.
        data = (
            [x for x in claim.links_from if x in frame.statements]
            if claim.type in (*WARRANTED, "comparison")
            else [
                f"S:{d}" if d in frame.keys else d
                for d in c.data
                if d in valid
                and not (d in frame.statements and frame.statements[d].type == "hypothesis")
            ]
        )
        cards.append(
            ToulminCard(
                claim_id=c.claim_id,
                claim=claim.text,
                data=data,
                warrant=c.warrant,
                warrant_source=source,
                reconstructed=source is None,
                backing=list(backing),
                backing_kinds=backing,
                qualifier=qualifier,
                main_qualifier=c.qualifier,
                concessions=concessions,
                rebuttals=rebuttals,
                from_exchanges=list(
                    dict.fromkeys(
                        c.from_exchanges + [x.exchange_id for x in mine if x.outcome != "struck"]
                    )
                ),
            )
        )
    cards, refused = review_warrants(ctx, cards, frame)
    stage_event(
        ctx,
        "cards_drawn",
        {
            "cards": len(cards),
            "reconstructed": sum(c.reconstructed for c in cards),
            "endorsed": sum(c.endorsed for c in cards),
        },
        summary=f"Drew {len(cards)} claims in six parts; "
        f"{sum(c.reconstructed for c in cards)} warrants reconstructed",
    )
    return StepResult(
        outputs={
            CARDS: {
                "cards": [c.model_dump(mode="json") for c in cards],
                "refused_warrants": refused,
            }
        },
        gaps=[f"toulmin: {p}" for p in left] + [f"warrant refused: {r}" for r in refused],
    )


def reworded(cards: list[ToulminCard], edits: dict, frame) -> tuple[list[ToulminCard], list[str]]:
    """The researcher's own wording of reconstructed warrants (``{claim_id: text}``), each held to
    the rules of a warrant (a general principle, not this study's results: The Craft of Research
    on warrants) and of the paper's text (no value outside the ledger). One that breaks them is
    refused with why and the card keeps its warrant."""
    out, refused = [], []
    edits = edits if isinstance(edits, dict) else {}
    known = {c.claim_id for c in cards if c.reconstructed}
    refused += [f"{k}: not a claim with a reconstructed warrant" for k in edits if k not in known]
    for c in cards:
        text = str(edits.get(c.claim_id) or "").strip() if c.claim_id in known else ""
        if not text:
            out.append(c)
            continue
        problems = warrant_problems(f"warrant {c.claim_id}", text, frame) + frame.text_problems(
            f"warrant {c.claim_id}", text
        )
        if problems:
            refused += problems
            out.append(c)
        else:
            out.append(c.model_copy(update={"warrant": text, "endorsed": True}))
    return out, refused


def review_warrants(
    ctx: RunContext, cards: list[ToulminCard], frame
) -> tuple[list[ToulminCard], list[str]]:
    """The warrants no source states, shown to the researcher (light and guided runs): a warrant
    is the principle that lets the reason count for the claim, and readers must grant it (The
    Craft of Research on warrants), so the authors decide whether they hold it. They endorse
    them, reword them, or keep them marked as reconstructed; auto runs keep them marked."""
    open_ = [c for c in cards if c.reconstructed]
    if not open_ or ctx.mode == InteractionMode.auto:
        return cards, []
    stage_event(
        ctx,
        "warrants_open",
        {
            "warrants": [
                {"claim_id": c.claim_id, "claim": c.claim, "warrant": c.warrant} for c in open_
            ]
        },
        summary=f"{len(open_)} warrants no source states, for you to decide",
    )
    listed = "\n".join(f"- {c.claim_id}: {c.warrant}" for c in open_)
    answer = ctx.ask(
        f"{len(open_)} warrant{'s' if len(open_) != 1 else ''} no source states. Do you hold "
        f"them as the study's own assumptions?\n{listed}",
        [
            AskOption(id="keep", label="Keep them marked as reconstructed"),
            AskOption(id="endorse", label="Endorse them as our assumptions"),
            AskOption(id="reword", label="Reword them"),
        ],
        "keep",
        "No source states these principles; readers must grant them for the reasons to count. "
        + "; ".join(f"{c.claim_id}: {c.warrant}" for c in open_),
        # the researcher decides on these warrants, so every one of them is shown whole
        preserve_prompt=True,
    )
    if answer.option_id == "endorse":
        return [
            c.model_copy(update={"endorsed": True}) if c.reconstructed else c for c in cards
        ], []
    if answer.option_id == "reword":
        return reworded(cards, answer.params.get("warrants", {}), frame)
    return cards, []


def cards_of(ctx: RunContext) -> list[ToulminCard]:
    return [ToulminCard.model_validate(c) for c in ctx.read_json("toulmin", CARDS)["cards"]]


#: An id of this study: a hypothesis, an analysis or a check ("H1", "A1-course", "D1").
STUDY_ID = re.compile(r"\b[A-Z]{1,2}\d+(?:-[\w]+)?\b|\{\{")


def warrant_problems(where: str, warrant: str, frame) -> list[str]:
    """A warrant is a general principle: when a general circumstance holds, a general consequence
    follows, and the reason and the claim are instances of the two (The Craft of Research, 11.2,
    11.4.5). One that names this study's own hypotheses, analyses, treatments or values is the
    reason and the claim said again, and licenses nothing."""
    treatments = {t.treatment_id for t in frame.evidence.pkg.protocol.specification.treatments}
    named = sorted(
        {m[0] for m in STUDY_ID.finditer(warrant) if m[0] != "{{"}
        | {t for t in treatments if re.search(rf"(?<![\w-]){re.escape(t)}(?![\w-])", warrant)}
    )
    if not named and "{{" not in warrant:
        return []
    what = f" ({', '.join(named)})" if named else ""
    return [
        f"{where}: the warrant names this study's own results{what}: state the general principle "
        "the reason and the claim are instances of, “When <a general circumstance>, <a general "
        "consequence>” (The Craft of Research, 11.2), never the reason and the claim again"
    ]
