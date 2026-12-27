"""S04 Multi-Agent Argumentation: argue every claim before it is drawn.

Each claim is argued under its scheme; each critical question of the scheme is one exchange.
What the record answers, code answers. For the rest, the critic the question belongs to
challenges (the review model), the Proponent replies (the stage model) and a separate Judge
rules (the review model, in its own call). A challenge that names no ground in the record is
struck. What two rounds leave undecided goes to the researcher."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any, ClassVar

from logos_contract import InteractionMode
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
from logos_writing.bank.threats import frame_threats, record_design
from logos_writing.evidence import default_rule, fmt, judge
from logos_writing.paper import (
    Frame,
    adds_nothing,
    measure_only_problems,
    qualifier_problems,
    source_spans,
)
from logos_writing.parallel import in_order, side_by_side
from logos_writing.prompts import CRITIC, JUDGE, REPLY
from logos_writing.steps.common import (
    DEBATE,
    DEBATE_DRAFT,
    DECISIONS,
    RULINGS,
    ask,
    bank_frame_of,
    checks_brief,
    frame_of,
    in_researcher_words,
    ledger_lines,
    package_of,
    reworded,
    show_draft,
    sources_brief,
    stage_event,
    statements_brief,
    without_empties,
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
                        "Units are not independent, but the interval that resamples dependent "
                        "units together gives the same verdict."
                        if same
                        else "Units are not independent, and the interval that resamples "
                        "dependent units together changes the verdict."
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
        ruling, keys = framing_ruling(claim, analysis, primary, rule, frame)
        return x.model_copy(
            update={
                "outcome": "closed_from_record",
                "by": "record",
                "reply_grounds": keys,
                # The answer as the record gives it, every value by its mark.
                "ruling": ruling,
                # The answer as the paper gives it, in the Discussion, which prints no value the
                # Results report: the same reading in words.
                "reply": framing_words(claim, primary, rule),
            }
        )
    return None


def _part(label: str) -> str:
    """A part's label lowered to sit inside a sentence (an abbreviation keeps its case)."""
    head = label.split(" ", 1)[0]
    return label if len(head) > 1 and head[1].isupper() else label[:1].lower() + label[1:]


def _the(part: str) -> str:
    """A part's label with its article ("the gain below the median"); a name keeps its own."""
    head = part.split(" ", 1)[0]
    if head in ("the", "a", "an") or head[:1].isupper() or any(ch.isdigit() for ch in head):
        return part
    return f"the {part}"


def framing_words(claim: Statement, primary, rule) -> str:
    """What an inconclusive result is, as the Discussion says it: the reading of
    ``framing_ruling`` with no value printed, since the Results report them and the Discussion
    says what they mean. Which way the estimate went, why the decision rule did not count it,
    and, for an interval that holds the null value, that a difference as large as its end on
    the predicted side cannot be ruled out."""
    hypothesis = claim.hypothesis_id or "the hypothesis"
    up = rule.direction == "greater"
    null = f"{rule.null_value:g}" if rule.null_value else "zero"
    # The estimate is named by what it compares, so two hypotheses read in one paragraph are two
    # results, not one sentence said twice with another label.
    of = f"The estimate of {_the(_part(primary.label))}" if primary.label else "The estimate"
    if primary.estimate == rule.null_value:
        went = f"{of} was exactly {null}"
    elif (primary.estimate > rule.null_value) == up:
        went = f"{of} went in the direction {hypothesis} predicted"
    else:
        went = f"{of} went against the direction {hypothesis} predicted"
    has = primary.ci_low is not None and primary.ci_high is not None
    if has and primary.ci_low <= rule.null_value <= primary.ci_high:
        end = "upper" if up else "lower"
        return (
            f"{went}, but its interval includes {null}, so a difference as large as its {end} "
            "end, in the predicted direction, cannot be ruled out: the result is no clear "
            "difference, not evidence of none."
        )
    if not has:
        why, read = (
            "it has no interval, so the decision rule could not count it",
            "no clear difference",
        )
    elif rule.min_effect is not None:
        why = (
            f"its interval lies wholly on the predicted side of {null}, but the estimate is short "
            "of the minimum effect the protocol set"
        )
        read = "no difference of the size that matters"
    else:
        why, read = f"its interval includes {null}", "no clear difference"
    return f"{went}; because {why}, the result is {read}, not the absence of a difference."


def framing_ruling(
    claim: Statement, analysis, primary, rule, frame: Frame
) -> tuple[str, list[str]]:
    """What an inconclusive result is, written by code from the record: which way its estimate
    went against the direction its hypothesis predicts, the values of the parts it is the
    difference of, and why the decision rule did not count it (for an interval that includes no
    difference, how far it reaches the way the hypothesis predicted), every value printed by its
    mark.
    Returns the sentence and the ledger keys it prints. "No clear difference" alone says nothing
    of a result that went against its prediction (an estimate of the wrong sign is still read as
    no clear difference, but the reader is told which way it went)."""
    ledger = frame.ledger
    pkg = frame.evidence.pkg
    key = primary.comparison_id
    keys = [key]
    hypothesis = claim.hypothesis_id or "the hypothesis"
    up = rule.direction == "greater"
    if primary.estimate == rule.null_value:
        went = f"The estimate {{{{{key}}}}} showed no difference at all"
    elif (primary.estimate > rule.null_value) == up:
        went = f"The estimate {{{{{key}}}}} went in the direction {hypothesis} predicted"
    else:
        went = f"The estimate {{{{{key}}}}} went against the direction {hypothesis} predicted"
    parts = [
        c
        for c in pkg.results.comparisons
        if c.analysis_id == analysis.analysis_id
        and c.role == "component"
        and c.comparison_id in ledger
    ]
    if parts:
        went += ", with " + " and ".join(
            f"{_the(_part(c.label))} {{{{{c.comparison_id}}}}}" for c in parts
        )
        keys += [c.comparison_id for c in parts]
    verdict, _ = judge(primary, rule)
    # The end of the interval on the side the hypothesis predicted: the largest difference that
    # way the interval leaves open. "Includes no difference" alone reads as no effect; the size
    # it cannot rule out is what the reader needs.
    reach = f"{key}.{'hi' if up else 'lo'}"
    crosses = (
        primary.ci_low is not None
        and primary.ci_high is not None
        and primary.ci_low <= rule.null_value <= primary.ci_high
    )
    # The interval is said to hold the null value by its number: "includes no difference" reads,
    # to a reader and to the paper's own check, as a finding that there is none.
    null = f"{rule.null_value:g}" if rule.null_value else "zero"
    if crosses and reach in ledger:
        keys.append(reach)
        return (
            f"{went}; its interval includes {null} but reaches {{{{{reach}}}}}: a difference "
            "that large in the predicted direction cannot be ruled out, so the result is no clear "
            "difference, not evidence of none.",
            keys,
        )
    interval = f"{key}.ci" if f"{key}.ci" in ledger else None
    if interval:
        keys.append(interval)
    said = f"its interval {{{{{interval}}}}}" if interval else "its interval"
    if primary.ci_low is None or primary.ci_high is None:
        why = "it has no interval, so the decision rule could not count it"
        read = "no clear difference"
    elif (
        verdict == "not_shown"
        and rule.min_effect is not None
        and (primary.ci_low > rule.null_value if up else primary.ci_high < rule.null_value)
    ):
        why = (
            f"{said} lies wholly on the predicted side of no difference, but the estimate is "
            "short of the minimum effect the protocol set"
        )
        read = "no difference of the size that matters"
    else:
        why = f"{said} includes {null}"
        read = "no clear difference"
    return (
        f"{went}; because {why}, we read the result as {read}, not as the absence of a difference.",
        keys,
    )


class Challenge(BaseModel):
    exchange_id: str
    challenge: str = Field(min_length=1)
    grounds: list[str] = Field(default_factory=list)


class CriticOut(BaseModel):
    ENTRIES: ClassVar = ("challenges", "exchange_id")

    challenges: list[Challenge]


class Reply(BaseModel):
    exchange_id: str
    reply: str = Field(min_length=1)
    grounds: list[str] = Field(default_factory=list)
    qualifier: str = ""


class ReplyOut(BaseModel):
    ENTRIES: ClassVar = ("replies", "exchange_id")

    replies: list[Reply]


class Ruling(BaseModel):
    exchange_id: str
    outcome: str = Field(description="answered, conceded, upheld or undecided")
    reason: str = Field(min_length=1)
    qualifier: str = ""
    grounds: list[str] = Field(
        default_factory=list,
        description="The ids the ruling rests on; for a challenge a stated limitation answers, "
        "that limitation's id.",
    )


class JudgeOut(BaseModel):
    ENTRIES: ClassVar = ("rulings", "exchange_id")

    rulings: list[Ruling]


def dealt_by_claim(exchanges: list[Exchange]) -> list[list[Exchange]]:
    """The exchanges in parts to be asked at once: each claim's own together, in their order. A
    ruling is held to what the same claim was granted before it (``check_rulings``), so a claim
    is never dealt between two parts."""
    parts: dict[str, list[Exchange]] = {}
    for x in exchanges:
        parts.setdefault(x.claim_id, []).append(x)
    return list(parts.values())


def _ids(want: list[Exchange], got: list[str]) -> list[str]:
    """One problem per missing answer, so an answer that drops many counts as worse than one
    that words a few badly. An answer to an exchange nobody asked is read by no one."""
    return [f"answer {x.exchange_id} too" for x in want if x.exchange_id not in got]


def restated_problems(
    where: str, qualifier: str, claim: str, earlier: list[str], limits: list[Statement]
) -> list[str]:
    """A concession whose qualifier adds no content word that the claim, an earlier concession
    on the same claim or the limitations the exchange rests on do not say already: the limit is
    stated, so the challenge is answered by it, and the claim would carry it twice."""
    if not adds_nothing(qualifier, " ".join([claim, *earlier, *(s.text for s in limits)])):
        return []
    named = ", ".join(s.statement_id for s in limits)
    by = f"the limitation it rests on ({named})" if named else "the claim's own scope"
    return [
        f"{where}: the qualifier “{qualifier.strip()}” says nothing that the claim, its earlier "
        f"concessions or {by} do not say already: rule it answered by "
        + (f"{named}, naming it in grounds," if named else "the claim's own scope")
        + " and give no qualifier"
    ]


def granted_before(asked: dict[str, Exchange], exchanges: dict[str, Exchange]) -> dict[str, list]:
    """The concessions each claim holds already, outside the exchanges being ruled on."""
    out: dict[str, list[str]] = {}
    for x in exchanges.values():
        if x.exchange_id not in asked and x.outcome == "conceded" and x.qualifier:
            out.setdefault(x.claim_id, []).append(x.qualifier)
    return out


def limits_of(r: Ruling, x: Exchange, frame: Frame) -> list[Statement]:
    """The stated limitations an exchange and its ruling rest on."""
    return [
        frame.statements[g]
        for g in dict.fromkeys([*x.challenge_grounds, *x.reply_grounds, *r.grounds])
        if g in frame.statements and frame.statements[g].type == "limitation"
    ]


def answer_restated(
    o: JudgeOut, open_: list[Exchange], exchanges: dict[str, Exchange], frame: Frame
) -> JudgeOut:
    """A concession whose qualifier says nothing new (``restated_problems``) is a challenge the
    stated limitation, or the claim's own scope, answers: code rules it so, in place, naming the
    limitation, and the judge's reason stays its own. Told of two such rulings the judge wrote
    all nine again to say what it had been told to (COIL run 52a0fa62: 47 s)."""
    asked = {x.exchange_id: x for x in open_}
    granted = granted_before(asked, exchanges)
    for r in o.rulings:
        x = asked.get(r.exchange_id)
        if x is None or r.outcome != "conceded" or not r.qualifier.strip():
            continue
        claim, limits = frame.statements.get(x.claim_id), limits_of(r, x, frame)
        said = granted.setdefault(x.claim_id, [])
        if restated_problems(r.exchange_id, r.qualifier, claim.text if claim else "", said, limits):
            r.outcome, r.qualifier = "answered", ""
            r.grounds = list(dict.fromkeys([*r.grounds, *(s.statement_id for s in limits)]))
        else:
            said.append(r.qualifier)
    return o


def upheld_on_result_problems(r: Ruling, x: Exchange | None, frame: Frame) -> list[str]:
    """A finding of a hypothesis is a result of the record, which stands above any judgement of
    it: a challenge the record does not meet limits how far it holds (a concession), and only
    the record itself, by a ledger key or a check it names, can show the result wrong."""
    claim = frame.statements.get(x.claim_id) if x is not None else None
    if claim is None or claim.type != "finding" or not claim.hypothesis_id:
        return []
    checks = {c.check_id for c in frame.evidence.pkg.results.checks}
    if any(g in frame.ledger or g in checks for g in r.grounds):
        return []
    return [
        f"{r.exchange_id}: {claim.statement_id} is a result of the record; a challenge the record "
        "does not meet is conceded with the qualifier it needs, and upheld only when a ledger key "
        "or a check of the record, named in grounds, shows the result wrong"
    ]


def check_rulings(
    o: JudgeOut, open_: list[Exchange], exchanges: dict[str, Exchange], frame: Frame
) -> list[str]:
    """What code holds a judge's rulings to: every exchange ruled, a known outcome, a concession
    with a qualifier of words the claim can carry that adds a limit not said already, and an
    answer that adds no qualifier."""
    problems = _ids(open_, [r.exchange_id for r in o.rulings])
    asked = {x.exchange_id: x for x in open_}
    # The concessions each claim holds already: outside this call, then those ruled before.
    granted = granted_before(asked, exchanges)
    for r in o.rulings:
        if r.outcome not in ("answered", "conceded", "upheld", "undecided"):
            problems.append(f"{r.exchange_id}: outcome is answered, conceded, upheld or undecided")
        if r.outcome == "conceded" and not r.qualifier.strip():
            problems.append(f"{r.exchange_id}: a concession gives its qualifier")
        if r.outcome == "upheld":
            problems += upheld_on_result_problems(r, asked.get(r.exchange_id), frame)
        if r.outcome == "answered" and r.qualifier.strip():
            problems.append(
                f"{r.exchange_id}: an answered challenge adds no qualifier: the claim stands as "
                "stated, or as the limitation that answers it already bounds it"
            )
        problems += frame.text_problems(r.exchange_id, r.qualifier)
        problems += qualifier_problems(r.exchange_id, r.qualifier)
        problems += measure_only_problems(r.exchange_id, r.qualifier, frame)
        x = asked.get(r.exchange_id)
        if x is None or r.outcome != "conceded" or not r.qualifier.strip():
            continue
        claim = frame.statements.get(x.claim_id)
        problems += restated_problems(
            r.exchange_id,
            r.qualifier,
            claim.text if claim else "",
            granted.get(x.claim_id, []),
            limits_of(r, x, frame),
        )
        granted.setdefault(x.claim_id, []).append(r.qualifier)
    return problems


def shown(x: Exchange) -> dict:
    """An exchange as the draft shows it: one nobody has ruled on yet has no outcome."""
    out = x.model_dump(mode="json")
    return out | ({"outcome": None, "by": None} if not x.ruling else {})


#: The most objections of their own a researcher may add in one debate.
MAX_OBJECTIONS = 5
OBJECTION_CHARS = (10, 500)


def objections_of(params: dict, claims: list[Statement]) -> tuple[list[Exchange], list[str]]:
    """The researcher's own objections, sent with their answer as ``objections``: each names a
    claim argued here, one of the critical questions of its scheme (Walton, Reed and Macagno,
    *Argumentation Schemes*), and says the objection in 10 to 500 characters. Each becomes an
    exchange the Proponent answers and the Judge rules on like any other; the rest are refused
    with why."""
    questions = {c.statement_id: {q.cq_id: q for q in questions_of(c)} for c in claims}
    out: list[Exchange] = []
    refused: list[str] = []
    raw = params.get("objections") or []
    if not isinstance(raw, list):
        return [], ["objections: a list of {claim_id, cq_id, text}"]
    for n, o in enumerate(raw):
        if n >= MAX_OBJECTIONS:
            refused.append(f"objection {n + 1}: at most {MAX_OBJECTIONS} objections")
            continue
        o = o if isinstance(o, dict) else {}
        claim, cq, text = o.get("claim_id"), o.get("cq_id"), str(o.get("text") or "").strip()
        if claim not in questions:
            refused.append(f"objection {n + 1}: {claim!r} is not a claim argued here")
        elif cq not in questions[claim]:
            refused.append(f"objection {n + 1}: {cq!r} is not a question of {claim}'s scheme")
        elif not OBJECTION_CHARS[0] <= len(text) <= OBJECTION_CHARS[1]:
            refused.append(
                f"objection {n + 1}: say it in {OBJECTION_CHARS[0]} to {OBJECTION_CHARS[1]} "
                "characters"
            )
        else:
            out.append(
                Exchange(
                    exchange_id=f"{claim}.{cq}.r{len(out) + 1}",
                    claim_id=claim,
                    cq_id=cq,
                    critic="researcher",
                    question=questions[claim][cq].text,
                    challenge=text,
                )
            )
    return out, refused


def ask_objections(
    ctx: RunContext, claims: list[Statement]
) -> tuple[list[Exchange], list[str], int]:
    """In a guided run, once the critics have spoken: the objections the researcher expects a
    reviewer to raise (The Craft of Research on acknowledgments and responses: a writer imagines
    the reader's objections). Returns the exchanges, what was refused, and the asks used."""
    if not ctx.settings.stage_reviews or ctx.mode == InteractionMode.auto or not claims:
        return [], [], 0
    stage_event(
        ctx,
        "objections_open",
        {
            "claims": [
                {
                    "claim_id": c.statement_id,
                    "text": c.text,
                    "questions": [{"cq_id": q.cq_id, "text": q.text} for q in questions_of(c)],
                }
                for c in claims
            ]
        },
        summary=f"Your objections: {len(claims)} claims you may object to",
    )
    answer = ctx.ask(
        "The critics have spoken. Add an objection you expect a reviewer to raise?",
        [
            AskOption(id="none", label="No, go on"),
            AskOption(id="add", label="Add my objections"),
        ],
        "none",
        "Guided run: the paper answers the objections a reader would raise, and you know your "
        "field's reviewers. Pick a claim and one of its critical questions, then say the "
        "objection.",
    )
    made, refused = objections_of(answer.params if answer.option_id == "add" else {}, claims)
    return made, refused, 1


def run(ctx: RunContext) -> StepResult:
    frame = frame_of(ctx, frozen=False)
    frame.statements = in_researcher_words(ctx, frame.statements)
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
        "sources": sources_brief(frame.sources, by_span=True),
        # What each source states, sentence by sentence: a claim about a source holds only what
        # the sentences it rests on (its spans) say.
        "source_sentences": source_spans(frame.sources),
        "checks": checks_brief(frame.evidence.pkg.results.checks),
        "deviations": without_empties(
            [d.model_dump(mode="json") for d in frame.evidence.pkg.protocol.deviations]
        ),
        "flags": without_empties(
            [f.model_dump(mode="json") for f in frame.evidence.pkg.results.flags]
        ),
        "settled_by_record": [
            x.model_dump(mode="json") for x in exchanges.values() if x.by == "record"
        ],
    }
    # Where a claim of this design can be wrong, as the Writing Bank knows it for this paper:
    # the threats of the researcher's design and of the paper's steps. A critic argues from the
    # record whether one applies; the judge rules.
    # Read against the record at the statements: each with whether it applies, on what ground,
    # and the analysis that checks it.
    from logos_writing.steps.axis import THREAT_TABLE
    from logos_writing.threat_signals import study_facts

    threats = (
        ctx.read_json("axis", THREAT_TABLE).get("threats")
        if ctx.exists("axis", THREAT_TABLE)
        else None
    ) or frame_threats(
        bank_frame_of(ctx), record_design(package_of(ctx)), study_facts(package_of(ctx))
    )
    if threats:
        context["threats"] = threats_brief(threats)
    compared = [c for c in claims if c.type == "comparison"]
    if compared:
        # A comparison is argued on what the two studies measured, on whom and how: this study's
        # metrics, and what the prior study's card states of its data, metrics and results.
        keys = {k for c in compared for k in c.sources}
        context["metrics"] = [
            m.model_dump(mode="json") for m in frame.evidence.pkg.protocol.specification.metrics
        ]
        context["prior_results"] = [a.as_json() for a in frame.atoms if a.key in keys and a.quoted]
    gaps: list[str] = []
    # A claim argued on an earlier pass of this run, on the same record, with the same words and
    # the same questions, keeps what was ruled then: a comment at the lock sends the argument
    # back for the claims it names, not for all of them (v144: one comment argued every claim
    # again, thirty minutes). The record is everything the critics read but the statements.
    basis = basis_of(claims, context)
    carried = carried_exchanges(ctx, basis)
    for exchange_id, x in carried.items():
        if exchange_id in exchanges:
            exchanges[exchange_id] = x
    open_ = [x for x in open_ if x.exchange_id not in carried]
    if carried:
        stage_event(
            ctx,
            "debate_carried",
            {"claims": sorted({x.claim_id for x in carried.values()}), "exchanges": len(carried)},
            summary=f"Kept the rulings of {len({x.claim_id for x in carried.values()})} claims "
            "argued before on the same record and words",
        )
    critics = [
        (critic, mine)
        for critic in ("method", "statistics", "scope", "sources")
        if (mine := [x for x in open_ if x.critic == critic])
    ]

    def critique(critic: str, mine: list) -> Callable[[], tuple[CriticOut, list[str]]]:
        return lambda: ask(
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
            check=lambda o, final: _ids(mine, [c.exchange_id for c in o.challenges]),
        )

    # Each critic reads its own questions of the same record, never another critic's: at once.
    heard_out = in_order(ctx, [critique(c, m) for c, m in critics])
    for (critic, _), (out, left) in zip(critics, heard_out, strict=True):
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
    mine, refused, asks_used = ask_objections(ctx, claims)
    for x in mine:  # kept without a ground of the record: a reviewer may name what is missing
        exchanges[x.exchange_id] = x
    if mine:
        heard.add("researcher")
        show("researcher", 0)
    gaps += [f"objection refused: {r}" for r in refused]
    for round_ in range(1, ROUNDS + 1):
        open_ = [x for x in exchanges.values() if x.outcome == "undecided" and x.challenge]
        if not open_:
            break
        ctx.checkpoint()
        # Each exchange is answered and ruled on its own words and grounds: the exchanges are
        # dealt out by claim, one claim's together, and the parts asked at once.
        parts = dealt_by_claim(open_)

        def reply(part: list[Exchange], round_: int = round_):
            return lambda: ask(
                ctx,
                f"reply-{round_}-{part[0].claim_id}",
                role="stage",
                system=REPLY,
                task={
                    "kind": "reply",
                    "round": round_,
                    "exchanges": [x.model_dump(mode="json") for x in part],
                    **context,
                },
                schema=ReplyOut,
                check=lambda o, final: (
                    _ids(part, [r.exchange_id for r in o.replies])
                    + [
                        p
                        for r in o.replies
                        for p in (
                            *frame.text_problems(r.exchange_id, r.qualifier),
                            *qualifier_problems(r.exchange_id, r.qualifier),
                            *measure_only_problems(r.exchange_id, r.qualifier, frame),
                        )
                    ]
                ),
            )

        replies = []
        for got, left in side_by_side(ctx, [reply(x) for x in parts]):
            replies += got.replies
            gaps += [f"reply: {p}" for p in left]
        for r in replies:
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
        parts = [[exchanges[x.exchange_id] for x in part] for part in parts]

        def rule(part: list[Exchange], round_: int = round_):
            return lambda: ask(
                ctx,
                f"judge-{round_}-{part[0].claim_id}",
                role="review",
                system=JUDGE,
                task={
                    "kind": "judge",
                    "round": round_,
                    "exchanges": [x.model_dump(mode="json") for x in part],
                    **context,
                },
                schema=JudgeOut,
                check=lambda o, final: check_rulings(
                    answer_restated(o, part, exchanges, frame), part, exchanges, frame
                ),
            )

        rulings = []
        for got, left in side_by_side(ctx, [rule(x) for x in parts]):
            rulings += got.rulings
            gaps += [f"judge: {p}" for p in left]
        for r in rulings:
            if r.exchange_id in exchanges and r.outcome in (
                "answered",
                "conceded",
                "upheld",
                "undecided",
            ):
                was = exchanges[r.exchange_id]
                exchanges[r.exchange_id] = was.model_copy(
                    update={
                        "outcome": r.outcome,
                        "ruling": r.reason,
                        "by": "judge",
                        "qualifier": r.qualifier or was.qualifier,
                        # A limitation the ruling rests on is what answers the challenge.
                        "reply_grounds": list(
                            dict.fromkeys(
                                [*was.reply_grounds, *(g for g in r.grounds if g in valid)]
                            )
                        ),
                    }
                )
        show(f"judge-{round_}", round_)
    decisions = []
    for n, x in enumerate([x for x in exchanges.values() if x.outcome == "undecided"]):
        narrow = x.qualifier or "the claim is narrowed to what the record covers"
        if n < 3 - asks_used:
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
                "only three questions per stage, the objections' one included",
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
                "refused_objections": refused,
                "basis": basis,
                # the words each claim was argued in, so the lock knows a claim it rewords
                "argued": {c.statement_id: c.text for c in claims},
            },
            RULINGS: {"claims": list(by_claim.values())},
            DECISIONS: {"decisions": decisions},
        },
        gaps=gaps,
    )


#: What the critics read besides the statements: a change in it argues every claim again.
NOT_RECORD = ("claims", "statements", "settled_by_record")


def json_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, default=str, ensure_ascii=False).encode()
    ).hexdigest()


#: What a critic reads of a threat, and of one read as not applying, which it never raises.
OF_A_THREAT = (
    *("threat", "id", "name", "type", "applies", "ground", "refs", "mechanism", "mitigation"),
    *("coverage", "checks", "untested", "direction", "bears_on", "why", "status"),
)
OF_A_THREAT_APART = ("threat", "id", "name", "applies", "ground", "refs")


def threats_brief(threats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The threats as the critics read them: how each would work and how it is met, what the
    record says of it and what its checks leave untested. One the two readers agree does not
    apply here is named with the reason, for it is not raised."""
    return without_empties(
        [
            {
                k: t.get(k)
                for k in (
                    OF_A_THREAT_APART
                    if t.get("applies") == "no" and t.get("second_reader") == "agree"
                    else OF_A_THREAT
                )
            }
            for t in threats
        ]
    )


def basis_of(claims: list[Statement], context: dict) -> dict[str, str]:
    """For each claim, the digest of what its argument rests on: its own words, its critical
    questions and the record the critics read (``context`` without the statements)."""
    record = json_digest({k: v for k, v in context.items() if k not in NOT_RECORD})
    return {
        c.statement_id: json_digest(
            {
                "claim": statements_brief({c.statement_id: c}),
                "questions": [[q.cq_id, q.text, q.critic] for q in questions_of(c)],
                "record": record,
            }
        )
        for c in claims
    }


def carried_exchanges(ctx: RunContext, basis: dict[str, str]) -> dict[str, Exchange]:
    """The exchanges of the claims this step argued before, in this run, on the same basis.
    The step's output of the earlier pass stays in place when a later step sends the run back
    (the engine archives a copy and drops only the step's logs), so it is read here; on the
    first pass there is none, and every claim is argued."""
    if not ctx.exists("debate", DEBATE):
        return {}
    before = ctx.read_json("debate", DEBATE)
    same = {cid for cid, d in (before.get("basis") or {}).items() if basis.get(cid) == d}
    return {
        x.exchange_id: x
        for x in (Exchange.model_validate(e) for e in before.get("exchanges") or [])
        if x.claim_id in same and x.outcome != "undecided"
    }


def unargued(ctx: RunContext, words: dict[str, str] | None = None) -> list[str]:
    """The claims the researcher reworded at the lock that the debate has not argued in those
    words: their objections and replies answer words the paper no longer says. ``words``: the
    rewordings of a plan just built; the plan on file without them."""
    if not ctx.exists("debate", DEBATE):
        return []
    argued = ctx.read_json("debate", DEBATE).get("argued")
    if argued is None:
        return []
    words = reworded(ctx) if words is None else words
    return [k for k, text in words.items() if k in argued and argued[k] != text]


def exchanges_of(ctx: RunContext) -> list[Exchange]:
    return [Exchange.model_validate(x) for x in ctx.read_json("debate", DEBATE)["exchanges"]]
