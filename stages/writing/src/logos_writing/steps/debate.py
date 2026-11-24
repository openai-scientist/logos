"""S04 Multi-Agent Argumentation: argue every claim before it is drawn.

Each claim is argued under its scheme; each critical question of the scheme is one exchange.
What the record answers, code answers. For the rest, the critic the question belongs to
challenges (the review model), the Proponent replies (the stage model) and a separate Judge
rules (the review model, in its own call). A challenge that names no ground in the record is
struck. What two rounds leave undecided goes to the researcher."""

from __future__ import annotations

from logos_engine import AskOption, RunContext, StepResult
from pydantic import BaseModel, Field

from logos_writing.argument import (
    CLAIM_TYPES,
    SCHEMES,
    Exchange,
    Statement,
    questions_of,
    scheme_of,
)
from logos_writing.evidence import default_rule, fmt, judge
from logos_writing.paper import Frame, qualifier_problems
from logos_writing.prompts import CRITIC, JUDGE, REPLY
from logos_writing.steps.common import (
    DEBATE,
    DEBATE_DRAFT,
    DECISIONS,
    RULINGS,
    ask,
    frame_of,
    ledger_lines,
    show_draft,
    sources_brief,
    stage_event,
    statements_brief,
)

ROUNDS = 2


def grounds_of(frame: Frame) -> set[str]:
    """Every id a challenge or a reply may stand on."""
    pkg = frame.evidence.pkg
    return (
        set(frame.ledger)
        | set(frame.statements)
        | set(frame.keys)
        | {"lock"}
        | {c.check_id for c in pkg.results.checks}
        | {d.deviation_id for d in pkg.protocol.deviations}
        | {f.flag_id for f in pkg.results.flags}
        | {a.analysis_id for a in pkg.analyses()}
        | {c.comparison_id for c in pkg.results.comparisons}
    )


def record_answer(x: Exchange, claim: Statement, frame: Frame) -> Exchange | None:
    """The exchange as the record settles it, or None when only a debate can."""
    pkg = frame.evidence.pkg
    if claim.type != "finding" or not claim.analysis_ids:
        return None
    analysis = next((a for a in pkg.analyses() if a.analysis_id == claim.analysis_ids[0]), None)
    if analysis is None:
        return None
    rule = analysis.decision or default_rule(pkg, analysis)
    primary = next(
        (
            c
            for c in pkg.results.comparisons
            if c.analysis_id == analysis.analysis_id and c.role == "primary"
        ),
        None,
    )
    if primary is None:
        return None
    lock = pkg.protocol.lock
    if x.cq_id == "prespecified":
        planned = analysis in pkg.protocol.specification.analyses
        if planned and lock and lock.frozen_at <= pkg.execution.started_at:
            return x.model_copy(
                update={
                    "outcome": "closed_from_record",
                    "by": "record",
                    "reply_grounds": ["lock", analysis.analysis_id],
                    "ruling": f"{analysis.analysis_id} is in the protocol locked before the "
                    "first run.",
                }
            )
    if x.cq_id == "independence":
        checks = [
            c
            for c in pkg.results.checks
            if c.analysis_id == analysis.analysis_id and "independen" in c.assumption.lower()
        ]
        if any(c.status == "met" for c in checks):
            return x.model_copy(
                update={
                    "outcome": "closed_from_record",
                    "by": "record",
                    "reply_grounds": [c.check_id for c in checks],
                    "ruling": "The package checked the assumption and it holds.",
                }
            )
        robust = [
            c
            for c in pkg.results.comparisons
            if c.analysis_id == analysis.analysis_id and c.role == "robustness"
        ]
        if checks and robust:
            same = all(judge(r, rule)[0] == judge(primary, rule)[0] for r in robust)
            ids = [r.comparison_id for r in robust]
            # The answer names the check: Results prints its interval, and a result is printed
            # once; the grounds keep the keys it rests on.
            return x.model_copy(
                update={
                    "outcome": "closed_from_record" if same else "upheld",
                    "by": "record",
                    "reply_grounds": [checks[0].check_id, *ids],
                    "ruling": (
                        "Units are not independent, but the interval that resamples by group "
                        "gives the same verdict."
                        if same
                        else "Units are not independent, and the interval that resamples by "
                        "group changes the verdict."
                    ),
                }
            )
    if x.cq_id == "power" and primary.ci_low is not None and primary.ci_high is not None:
        up = rule.direction == "greater"
        bound = primary.ci_high if up else primary.ci_low
        key = f"{primary.comparison_id}.{'hi' if up else 'lo'}"
        if rule.min_effect is not None and abs(bound - rule.null_value) < rule.min_effect:
            return x.model_copy(
                update={
                    "outcome": "closed_from_record",
                    "by": "record",
                    "reply_grounds": [key],
                    "ruling": f"The interval ends at {{{{{key}}}}}, short of the minimum effect of "
                    f"{fmt(rule.min_effect)} the protocol cares about: a difference that large is "
                    "ruled out.",
                }
            )
        return x.model_copy(
            update={
                "outcome": "conceded",
                "by": "record",
                "reply_grounds": [key],
                "ruling": "The interval leaves room for a difference the study cannot rule out.",
                "qualifier": f"differences up to {{{{{key}}}}} cannot be ruled out",
            }
        )
    if x.cq_id == "framing":
        return x.model_copy(
            update={
                "outcome": "closed_from_record",
                "by": "record",
                # The answer as the paper gives it about the result, never about its checks.
                "ruling": "Because its interval includes no difference, we read the result as no "
                "clear difference, not as the absence of a difference.",
            }
        )
    return None


class Challenge(BaseModel):
    exchange_id: str
    challenge: str = Field(min_length=1)
    grounds: list[str] = Field(default_factory=list)


class CriticOut(BaseModel):
    challenges: list[Challenge]


class Reply(BaseModel):
    exchange_id: str
    reply: str = Field(min_length=1)
    grounds: list[str] = Field(default_factory=list)
    qualifier: str = ""


class ReplyOut(BaseModel):
    replies: list[Reply]


class Ruling(BaseModel):
    exchange_id: str
    outcome: str = Field(description="answered, conceded, upheld or undecided")
    reason: str = Field(min_length=1)
    qualifier: str = ""


class JudgeOut(BaseModel):
    rulings: list[Ruling]


def _ids(want: list[Exchange], got: list[str]) -> list[str]:
    missing = [x.exchange_id for x in want if x.exchange_id not in got]
    extra = sorted(set(got) - {x.exchange_id for x in want})
    out = []
    # One problem per missing answer, so an answer that drops many counts as worse than one
    # that words a few badly.
    out += [f"answer every exchange, the ones already accepted too: missing {x}" for x in missing]
    if extra:
        out.append(f"unknown exchanges {extra}")
    return out


def shown(x: Exchange) -> dict:
    """An exchange as the draft shows it: one nobody has ruled on yet has no outcome."""
    out = x.model_dump(mode="json")
    return out | ({"outcome": None, "by": None} if not x.ruling else {})


def run(ctx: RunContext) -> StepResult:
    frame = frame_of(ctx, frozen=False)
    statements = frame.statements
    valid = grounds_of(frame)
    claims = [
        s
        for s in statements.values()
        if s.type in CLAIM_TYPES and s.status not in ("blocked", "deferred")
    ]
    exchanges: dict[str, Exchange] = {}
    for claim in claims:
        for cq in questions_of(claim):
            x = Exchange(
                exchange_id=f"{claim.statement_id}.{cq.cq_id}",
                claim_id=claim.statement_id,
                cq_id=cq.cq_id,
                critic=cq.critic,
                question=cq.text,
            )
            exchanges[x.exchange_id] = record_answer(x, claim, frame) or x
    rows = [
        {
            "claim_id": c.statement_id,
            "scheme": scheme_of(c),
            "scheme_name": SCHEMES[scheme_of(c)][0],
        }
        for c in claims
    ]
    heard: set[str] = set()  # the critics whose challenges are in

    def show(through: str, round_: int) -> None:
        """Everything said so far, after each call (``through``): what the record settles, then
        each critic's challenges, each reply and each ruling as they come."""
        said = [x for x in exchanges.values() if x.by == "record" or x.critic in heard]
        show_draft(
            ctx,
            DEBATE_DRAFT,
            {
                "claims": rows,
                "exchanges": [shown(x) for x in said],
                "through": through,
                "round": round_,
                "done": False,
            },
        )

    show("record", 0)
    open_ = [x for x in exchanges.values() if x.outcome == "undecided"]
    context = {
        "claims": statements_brief({c.statement_id: c for c in claims}),
        "statements": statements_brief(statements),
        "ledger": ledger_lines(frame.evidence),
        "sources": sources_brief(frame.sources),
        "checks": [c.model_dump(mode="json") for c in frame.evidence.pkg.results.checks],
        "deviations": [d.model_dump(mode="json") for d in frame.evidence.pkg.protocol.deviations],
        "flags": [f.model_dump(mode="json") for f in frame.evidence.pkg.results.flags],
        "settled_by_record": [
            x.model_dump(mode="json") for x in exchanges.values() if x.by == "record"
        ],
    }
    gaps: list[str] = []
    for critic in ("method", "statistics", "scope", "sources"):
        mine = [x for x in open_ if x.critic == critic]
        if not mine:
            continue
        out, left = ask(
            ctx,
            f"critic-{critic}",
            role="review",
            system=CRITIC.replace("{critic}", critic),
            task={
                "kind": "critic",
                "critic": critic,
                "exchanges": [
                    x.model_dump(mode="json", include={"exchange_id", "claim_id", "question"})
                    for x in mine
                ],
                **context,
            },
            schema=CriticOut,
            check=lambda o, final, mine=mine: _ids(mine, [c.exchange_id for c in o.challenges]),
        )
        gaps += [f"critic {critic}: {p}" for p in left]
        for c in out.challenges:
            if c.exchange_id not in exchanges:
                continue
            grounds = [g for g in c.grounds if g in valid]
            exchanges[c.exchange_id] = exchanges[c.exchange_id].model_copy(
                update={
                    "challenge": c.challenge,
                    "challenge_grounds": grounds,
                    **(
                        {
                            "outcome": "struck",
                            "by": "judge",
                            "ruling": "The challenge names no ground in the record.",
                        }
                        if not grounds
                        else {}
                    ),
                }
            )
        heard.add(critic)
        show(f"critic-{critic}", 0)
    for round_ in range(1, ROUNDS + 1):
        open_ = [x for x in exchanges.values() if x.outcome == "undecided" and x.challenge]
        if not open_:
            break
        ctx.checkpoint()
        replies, left = ask(
            ctx,
            f"reply-{round_}",
            role="stage",
            system=REPLY,
            task={
                "kind": "reply",
                "round": round_,
                "exchanges": [x.model_dump(mode="json") for x in open_],
                **context,
            },
            schema=ReplyOut,
            check=lambda o, final, open_=open_: (
                _ids(open_, [r.exchange_id for r in o.replies])
                + [p for r in o.replies for p in frame.text_problems(r.exchange_id, r.qualifier)]
                + [p for r in o.replies for p in qualifier_problems(r.exchange_id, r.qualifier)]
            ),
        )
        gaps += [f"reply: {p}" for p in left]
        for r in replies.replies:
            if r.exchange_id in exchanges:
                exchanges[r.exchange_id] = exchanges[r.exchange_id].model_copy(
                    update={
                        "reply": r.reply,
                        "reply_grounds": [g for g in r.grounds if g in valid],
                        "qualifier": r.qualifier,
                        "rounds": round_,
                    }
                )
        show(f"reply-{round_}", round_)
        open_ = [exchanges[x.exchange_id] for x in open_]

        def check_rulings(o: JudgeOut, final: bool, open_=open_) -> list[str]:
            problems = _ids(open_, [r.exchange_id for r in o.rulings])
            for r in o.rulings:
                if r.outcome not in ("answered", "conceded", "upheld", "undecided"):
                    problems.append(
                        f"{r.exchange_id}: outcome is answered, conceded, upheld or undecided"
                    )
                if r.outcome == "conceded" and not r.qualifier.strip():
                    problems.append(f"{r.exchange_id}: a concession gives its qualifier")
                problems += frame.text_problems(r.exchange_id, r.qualifier)
                problems += qualifier_problems(r.exchange_id, r.qualifier)
            return problems

        rulings, left = ask(
            ctx,
            f"judge-{round_}",
            role="review",
            system=JUDGE,
            task={
                "kind": "judge",
                "round": round_,
                "exchanges": [x.model_dump(mode="json") for x in open_],
                **context,
            },
            schema=JudgeOut,
            check=check_rulings,
        )
        gaps += [f"judge: {p}" for p in left]
        for r in rulings.rulings:
            if r.exchange_id in exchanges and r.outcome in (
                "answered",
                "conceded",
                "upheld",
                "undecided",
            ):
                exchanges[r.exchange_id] = exchanges[r.exchange_id].model_copy(
                    update={
                        "outcome": r.outcome,
                        "ruling": r.reason,
                        "by": "judge",
                        "qualifier": r.qualifier or exchanges[r.exchange_id].qualifier,
                    }
                )
        show(f"judge-{round_}", round_)
    decisions = []
    for n, x in enumerate([x for x in exchanges.values() if x.outcome == "undecided"]):
        narrow = x.qualifier or "the claim is narrowed to what the record covers"
        if n < 3:
            answer = ctx.ask(
                f"{x.claim_id} is deadlocked on “{x.question}”. How should it stand?",
                [
                    AskOption(id="narrow", label=f"Narrow it: {narrow}"),
                    AskOption(id="drop", label="Let the challenge stand against the claim"),
                ],
                "narrow",
                f"{ROUNDS} rounds ended with no ruling from the record: {x.ruling}",
                action="debate_claim",
            )
            choice, by = answer.option_id, answer.by
        else:
            choice = ctx.assume(
                f"How should {x.claim_id} stand on {x.cq_id}?",
                ["narrow", "drop"],
                "narrow",
                "only three questions per stage",
            )
            by = "agent"
        decisions.append({"stop": "K04", "exchange": x.exchange_id, "answer": choice, "by": by})
        exchanges[x.exchange_id] = x.model_copy(
            update={
                "outcome": "conceded" if choice == "narrow" else "upheld",
                "by": "researcher",
                "qualifier": narrow if choice == "narrow" else "",
            }
        )
    by_claim: dict[str, dict] = {}
    for x in exchanges.values():
        entry = by_claim.setdefault(x.claim_id, {"claim_id": x.claim_id, "outcomes": {}})
        entry["outcomes"][x.outcome] = entry["outcomes"].get(x.outcome, 0) + 1
    for entry in by_claim.values():
        entry["stands"] = entry["outcomes"].get("upheld", 0) == 0
    stage_event(
        ctx,
        "debate_closed",
        {
            "claims": len(claims),
            "exchanges": len(exchanges),
            "by_record": sum(x.by == "record" for x in exchanges.values()),
            "upheld": sum(x.outcome == "upheld" for x in exchanges.values()),
        },
        summary=f"Argued {len(claims)} claims in {len(exchanges)} exchanges; "
        f"{sum(x.by == 'record' for x in exchanges.values())} settled by the record",
    )
    return StepResult(
        outputs={
            DEBATE: {
                "claims": rows,
                "exchanges": [x.model_dump(mode="json") for x in exchanges.values()],
            },
            RULINGS: {"claims": list(by_claim.values())},
            DECISIONS: {"decisions": decisions},
        },
        gaps=gaps,
    )


def exchanges_of(ctx: RunContext) -> list[Exchange]:
    return [Exchange.model_validate(x) for x in ctx.read_json("debate", DEBATE)["exchanges"]]
