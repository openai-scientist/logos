"""S05 Toulmin Decomposition: each argued claim in six parts, every part tied to the rulings it
came from. A warrant no verified source states is drawn as reconstructed, never quoted."""

from __future__ import annotations

from logos_engine import RunContext, StepResult
from pydantic import BaseModel, Field

from logos_writing.argument import CLAIM_TYPES, ToulminCard
from logos_writing.paper import qualifier_problems, rerun_scope_problems, resample_unit_problems
from logos_writing.prompts import TOULMIN
from logos_writing.steps.common import (
    TOULMIN as CARDS,
)
from logos_writing.steps.common import (
    ask,
    frame_of,
    ledger_lines,
    sources_brief,
    stage_event,
    statements_brief,
)
from logos_writing.steps.debate import exchanges_of, grounds_of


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


def run(ctx: RunContext) -> StepResult:
    frame = frame_of(ctx, frozen=False)
    exchanges = exchanges_of(ctx)
    claims = {
        s.statement_id: s
        for s in frame.statements.values()
        if s.type in CLAIM_TYPES and s.status not in ("blocked", "deferred")
    }
    pkg = frame.evidence.pkg
    backing_ids = (
        set(frame.keys)
        | {c.check_id for c in pkg.results.checks}
        | {"lock"}
        | {d.deviation_id for d in pkg.protocol.deviations}
    )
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
            # A gap or a background statement rests on the sources that show it.
            cites = (
                set(frame.keys)
                if claims.get(c.claim_id)
                and claims[c.claim_id].type
                in (
                    "gap",
                    "background",
                )
                else set()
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
            problems += frame.text_problems(where, c.qualifier)
            problems += qualifier_problems(where, c.qualifier, carried=True)
            if c.claim_id in frame.statements:
                claim = frame.statements[c.claim_id].text
                problems += rerun_scope_problems(where, c.qualifier, claim, frame)
                # The qualifier is said with the claim's values: it names their resampling unit.
                problems += [
                    f"{where}: {p}" for p in resample_unit_problems(f"{claim} {c.qualifier}", frame)
                ]
        return problems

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
        },
        schema=CardsOut,
        check=check,
    )
    cards = []
    for c in out.cards:
        if c.claim_id not in claims:
            continue
        mine = [x for x in exchanges if x.claim_id == c.claim_id]
        qualifier = c.qualifier
        for x in mine:  # every concession qualifies the claim, in the record's own words
            if x.outcome == "conceded" and x.qualifier and x.qualifier not in qualifier:
                qualifier = f"{qualifier}; {x.qualifier}"
        rebuttals = list(c.rebuttals) + [
            x.challenge for x in mine if x.outcome == "upheld" and x.challenge not in c.rebuttals
        ]
        source = c.warrant_source if c.warrant_source in frame.keys else None
        cards.append(
            ToulminCard(
                claim_id=c.claim_id,
                claim=claims[c.claim_id].text,
                # A source a claim rests on is a source node of the graph, not a value.
                data=[
                    f"S:{d}" if d in frame.keys else d
                    for d in c.data
                    if d in valid
                    and not (d in frame.statements and frame.statements[d].type == "hypothesis")
                ],
                warrant=c.warrant,
                warrant_source=source,
                reconstructed=source is None,
                backing=[b for b in c.backing if b in backing_ids],
                qualifier=qualifier,
                main_qualifier=c.qualifier,
                rebuttals=rebuttals,
                from_exchanges=list(
                    dict.fromkeys(
                        c.from_exchanges + [x.exchange_id for x in mine if x.outcome != "struck"]
                    )
                ),
            )
        )
    stage_event(
        ctx,
        "cards_drawn",
        {"cards": len(cards), "reconstructed": sum(c.reconstructed for c in cards)},
        summary=f"Drew {len(cards)} claims in six parts; "
        f"{sum(c.reconstructed for c in cards)} warrants reconstructed",
    )
    return StepResult(
        outputs={CARDS: {"cards": [c.model_dump(mode="json") for c in cards]}},
        gaps=[f"toulmin: {p}" for p in left],
    )


def cards_of(ctx: RunContext) -> list[ToulminCard]:
    return [ToulminCard.model_validate(c) for c in ctx.read_json("toulmin", CARDS)["cards"]]
