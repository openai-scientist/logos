"""S03 Scientific Axis-4 Labelling: every scientific statement with its type and epistemic
status, linked into a lifecycle (gap, question, hypothesis, finding, conclusion, implication) that
limitations bound. Code seeds what the package fixes; the Statement Scientist words them and adds
the rest; code blocks what the claim ceiling forbids."""

from __future__ import annotations

import re
from collections.abc import Iterable

from logos_engine import AskOption, RunContext, StepResult
from pydantic import BaseModel, Field

from logos_writing.argument import Statement, StatementType, Status
from logos_writing.evidence import COMPARED, Evidence, ceiling_of_package, treatment_means
from logos_writing.feedback import Feedback
from logos_writing.frame import BOUNDING
from logos_writing.paper import typed_verdict_problems
from logos_writing.prompts import STATEMENTS
from logos_writing.steps.common import (
    DATA_REPORT,
    DECISIONS,
    LIFECYCLE,
    ask,
    brief,
    case_of,
    ceiling_of,
    frame_of,
    ledger_lines,
    running,
    sources_brief,
    stage_event,
)
from logos_writing.steps.common import (
    STATEMENTS as REGISTRY,
)
from logos_writing.story import deferred_gap
from logos_writing.style import CAUSAL

GATE = "lock_claims"
NEW_PREFIX = {
    "gap": "GAP",
    "background": "BG",
    "conclusion": "C",
    "implication": "IMP",
    "limitation": "LIM",
}
STATUS_OF = {"supported": "supported", "not_shown": "inconclusive", "contradicted": "contradicted"}
#: A claim about other sites or everyone, which one site cannot carry.
WIDER = re.compile(
    r"\b(other|any|all|every)\s+(institutions?|universities|polytechnics|schools|colleges|"
    r"countries|settings|populations|sites|hospitals)\b|\bgenerali[sz](e|es|ed|ation)\b",
    re.I,
)


def deferred_text(hypothesis_id: str, reason: str) -> str:
    """A deferred hypothesis with why, its verdict printed from its mark as in every text a
    writer copies; a reason that opens with the verdict word goes on from the mark ("H5 was
    {{H5.verdict}} in the plan")."""
    mark = f"{hypothesis_id} was {{{{{hypothesis_id}.verdict}}}}"
    rest = re.sub(r"^\s*deferred\b\s*", "", reason, flags=re.I)
    if rest != reason:
        return f"{mark} {rest}".rstrip()
    return f"{mark}: {reason}" if reason else mark


def model_means(evidence: Evidence) -> list[str]:
    """The ledger keys of each treatment's mean of the primary metric (the metric of the first
    confirmatory analysis), in the order of the treatments."""
    spec = evidence.pkg.protocol.specification
    metric = next((a.metric_id for a in spec.analyses if a.analysis_class == "confirmatory"), None)
    if metric is None:
        return []
    out = []
    for t in spec.treatments:
        own = re.compile(rf"(^|[-_.]){re.escape(t.treatment_id)}[-_.]{re.escape(metric)}($|[-_.])")
        key = next(
            (
                d.descriptive_id
                for d in evidence.pkg.results.descriptives
                if own.search(d.descriptive_id) and d.descriptive_id in evidence.ledger
            ),
            None,
        )
        if key:
            out.append(key)
    return out


#: Seeds whose text code writes from figures it computed.
WORDED_BY_CODE = ("N-ceiling", "LIM-ceiling")


def ceiling_statements(evidence: Evidence, left_out: Iterable[str] = ()) -> list[Statement]:
    """What the ceiling means for the results, in figures code computes: how much of it the best
    compared treatment reaches and the room left above it, which bounds any gain a model could
    show over that treatment. A comparison against that treatment is bounded the same way."""
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    ceiling = ceiling_of_package(pkg)
    if ceiling is None or ceiling.metric_id is None:
        return []
    metric = running(next(m.name for m in spec.metrics if m.metric_id == ceiling.metric_id))
    roles = {t.treatment_id: t.role for t in spec.treatments}
    means = treatment_means(pkg, ceiling.metric_id)
    compared = {t: d for t, d in means.items() if roles.get(t) in COMPARED}
    if not compared:
        return []
    top = max(compared, key=lambda t: compared[t].value)
    mean = compared[top].descriptive_id
    keys = ["ceiling", f"{mean}.of-ceiling", f"{mean}.room"]
    text = (
        f"{top} reached {{{{{mean}.of-ceiling|pct}}}} of the highest {metric} the data allow "
        f"as the experiment computed it ({{{{ceiling}}}}), so no model's mean could pass its mean "
        f"by more than {{{{{mean}.room}}}}"
    )
    base = next(
        (
            c.control_treatment_id
            for c in pkg.results.comparisons
            if c.role == "primary"
            and c.target_treatment_id == top
            and c.control_treatment_id in means
        ),
        None,
    )
    if base:
        room = f"{means[base].descriptive_id}.room"
        keys.append(room)
        text += f"; {base} lay {{{{{room}}}}} below the ceiling"
    out = [
        Statement(
            statement_id="N-ceiling",
            type="note",
            status="established",
            text=text + ".",
            keys=[k for k in keys if k in evidence.ledger],
        )
    ]
    bounded = [
        c
        for c in pkg.results.comparisons
        if c.role == "primary"
        and c.control_treatment_id == top
        and c.metric_id == ceiling.metric_id
        and c.analysis_id not in left_out
    ]
    if bounded:
        names = ", ".join(f"{c.label} ({c.comparison_id})" for c in bounded)
        out.append(
            Statement(
                statement_id="LIM-ceiling",
                type="limitation",
                status="bounded",
                # The bound holds for the mean over the splits; an interval that resamples
                # students may pass it, since the number of dropouts changes with the resample.
                text=f"The ceiling leaves {{{{{mean}.room}}}} above the mean of {top}, so the mean "
                f"gain of {names} over the splits could not pass it, whatever the models.",
                keys=[f"{mean}.room"],
                analysis_ids=[c.analysis_id for c in bounded],
            )
        )
    return out


def seed(evidence: Evidence, left_out: list[str]) -> list[Statement]:
    """The statements the package fixes, with their keys and obligations."""
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    ob = {o.obligation_id: o for o in evidence.obligations}
    out = [
        Statement(statement_id="Q1", type="question", status="approved", text=spec.question),
        Statement(
            statement_id="O1",
            type="objective",
            status="approved",
            text=spec.objective,
            links_from=["Q1"],
        ),
    ]
    findings = 0
    for j in evidence.judgements:
        h = next(x for x in spec.hypotheses if x.hypothesis_id == j.hypothesis_id)
        out.append(
            Statement(
                statement_id=h.hypothesis_id,
                type="hypothesis",
                status="deferred" if j.verdict == "deferred" else "tested",
                text=h.statement,
                keys=[f"{h.hypothesis_id}.verdict"],
                links_from=["Q1"],
                hypothesis_id=h.hypothesis_id,
            )
        )
        if j.verdict == "deferred":
            out.append(
                Statement(
                    statement_id=f"LIM-{h.hypothesis_id}",
                    type="limitation",
                    status="bounded",
                    text=deferred_text(h.hypothesis_id, h.reason or ""),
                    keys=[f"{h.hypothesis_id}.verdict"],
                    hypothesis_id=h.hypothesis_id,
                    obligations=[f"report-{h.hypothesis_id}"],
                )
            )
            continue
        if j.verdict == "untested":
            continue
        findings += 1
        o = ob.get(f"report-{h.hypothesis_id}")
        keys = [k for group in (o.requires if o else []) for k in group[:1]]
        out.append(
            Statement(
                statement_id=f"F{findings}",
                type="finding",
                status=STATUS_OF[j.verdict],
                keys=keys,
                links_from=[h.hypothesis_id],
                hypothesis_id=h.hypothesis_id,
                analysis_ids=j.analysis_ids,
                obligations=[f"report-{h.hypothesis_id}"] if o else [],
            )
        )
    out += ceiling_statements(evidence, left_out)
    means = model_means(evidence)
    if len(means) > 1:
        # What the first table shows: the overview of Results needs a statement to open with.
        out.append(
            Statement(statement_id="N-models", type="note", status="established", keys=means)
        )
    # The robustness checks of each planned analysis: Results reports them after the planned
    # results, with what the check is for.
    for a in pkg.analyses():
        if a.analysis_class == "exploratory" or a.analysis_id in left_out:
            continue
        keys = [
            c.comparison_id
            for c in pkg.results.comparisons
            if c.analysis_id == a.analysis_id and c.role == "robustness"
        ]
        if not keys:
            continue
        checks = [
            f"check-{c.check_id}"
            for c in pkg.results.checks
            if c.analysis_id == a.analysis_id and f"check-{c.check_id}" in ob
        ]
        out.append(
            Statement(
                statement_id=f"R-{a.analysis_id}",
                type="note",
                status="established",
                keys=keys,
                analysis_ids=[a.analysis_id],
                obligations=checks,
            )
        )
    for a in pkg.analyses():
        if a.analysis_class != "exploratory" or a.analysis_id in left_out:
            continue
        keys = [c.comparison_id for c in pkg.results.comparisons if c.analysis_id == a.analysis_id]
        keys += [
            d.descriptive_id for d in pkg.results.descriptives if d.analysis_id == a.analysis_id
        ]
        out.append(
            Statement(
                statement_id=f"N-{a.analysis_id}",
                type="note",
                status="exploratory",
                keys=keys[:12],
                analysis_ids=[a.analysis_id],
                obligations=[f"added-{a.analysis_id}"] if f"added-{a.analysis_id}" in ob else [],
            )
        )
    for c in pkg.results.checks:
        if c.status == "met":
            out.append(
                Statement(
                    statement_id=f"AS-{c.check_id}",
                    type="assumption",
                    status="assumed",
                    text=c.assumption,
                    analysis_ids=[c.analysis_id],
                )
            )
        elif c.status == "violated":
            o = ob.get(f"check-{c.check_id}")
            out.append(
                Statement(
                    statement_id=f"LIM-{c.check_id}",
                    type="limitation",
                    status="bounded",
                    keys=[k for group in (o.requires if o else []) for k in group[:1]],
                    analysis_ids=[c.analysis_id],
                    obligations=[o.obligation_id] if o else [],
                )
            )
    for d in pkg.protocol.deviations:
        o = ob.get(f"deviation-{d.deviation_id}")
        out.append(
            Statement(
                statement_id=f"LIM-{d.deviation_id}",
                type="limitation",
                status="bounded",
                keys=[k for group in (o.requires if o else []) for k in group[:4]],
                obligations=[o.obligation_id] if o else [],
            )
        )
    for f in pkg.results.flags:
        o = ob.get(f"flag-{f.flag_id}")
        out.append(
            Statement(
                statement_id=f"LIM-{f.flag_id}",
                type="limitation",
                status="bounded",
                keys=[k for group in (o.requires if o else []) for k in group[:2]],
                obligations=[o.obligation_id] if o else [],
            )
        )
    for o in evidence.obligations:
        if o.kind in ("condition", "missing_item", "failure"):
            out.append(
                Statement(
                    statement_id=f"LIM-{o.obligation_id}",
                    type="limitation",
                    status="bounded",
                    text=o.what,
                    obligations=[o.obligation_id],
                )
            )
    return out


def stated_by_record(code: str, groups: str | None, pkg) -> bool:
    """A data-report bound the record already states in its own words, so the paper says it
    once: units that share a group, when a violated assumption of the record belongs to an
    analysis whose robustness check resamples by that group."""
    if code != "groups-checked" or not groups:
        return False
    by_group = {
        c.analysis_id
        for c in pkg.results.comparisons
        if c.role == "robustness" and groups.lower() in (c.method or "").lower()
    }
    return any(c.status == "violated" and c.analysis_id in by_group for c in pkg.results.checks)


#: The version of the standard statements of a model that ranks people.
LIBRARY = "predictive_people.v1"


def library_statements(pkg) -> list[Statement]:
    """The standard statements a predictive study of people makes about its model: who decides,
    what it is not for, what a wrong flag costs, and which groups were examined. Only when the
    unit is a person and the data are personal."""
    spec = pkg.protocol.specification
    if spec.claim_kind != "predictive" or not any(d.personal_data for d in pkg.provenance.data):
        return []
    unit = (spec.units[0].name if spec.units else "person").lower()
    texts = {
        "LIB-use-1": "A ranking supports a decision by people; it does not decide who receives "
        "support.",
        "LIB-use-2": "The ranking is not intended for decisions about admission, grading or "
        "sanctions.",
        "LIB-harm-1": f"A {unit} wrongly flagged may receive unneeded contact, and a {unit} "
        "wrongly not flagged may miss support.",
        "LIB-fair-1": f"Performance may differ between groups of {unit}s; the groups examined "
        "here are listed, and others were not examined.",
    }
    return [
        Statement(statement_id=sid, type="limitation", status="bounded", text=t, origin="library")
        for sid, t in texts.items()
    ]


class StatementOut(BaseModel):
    statement_id: str
    type: StatementType
    status: Status
    text: str = Field(min_length=1)
    keys: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    links_from: list[str] = Field(default_factory=list)
    blocked_reason: str | None = None


class RegistryOut(BaseModel):
    statements: list[StatementOut] = Field(min_length=1)


def run(ctx: RunContext, feedback: Feedback) -> StepResult:
    frame = frame_of(ctx, frozen=False)
    evidence = frame.evidence
    left_out = ctx.read_json("data_report", DECISIONS).get("left_out_analyses", [])
    seeds = {s.statement_id: s for s in seed(evidence, left_out)}
    # A data-report warning that bounds the claims is a limitation the paper must state.
    report = ctx.read_json("data_report", DATA_REPORT)
    for r in report["rules"]:
        bounds = r["status"] == "warn" and r["code"] in BOUNDING
        if bounds and not stated_by_record(
            r["code"], report["profile"].get("groups"), evidence.pkg
        ):
            sid = f"LIM-{r['code']}"
            seeds[sid] = Statement(
                statement_id=sid, type="limitation", status="bounded", text=r["text"]
            )
    # A model that ranks people carries the standard statements of its use, harm and fairness;
    # the researcher approves their words with the claims.
    for st in library_statements(evidence.pkg):
        seeds[st.statement_id] = st
    # Statements code words itself, from figures it computed or a rule it applied: the model
    # sees them but never rewords them.
    worded = {
        sid
        for sid in seeds
        if sid in WORDED_BY_CODE
        or sid.removeprefix("LIM-") in BOUNDING
        or seeds[sid].origin == "library"
    }
    ceiling = ceiling_of(ctx)
    sites = report["profile"]["sites"]
    # What the study asks, and what it left untested: a gap is worded from the first.
    spec = evidence.pkg.protocol.specification
    hypotheses = [s for s in seeds.values() if s.type == "hypothesis"]
    asked = " ".join(
        [spec.question, spec.objective] + [h.text for h in hypotheses if h.status != "deferred"]
    )
    reasons = {h.hypothesis_id: h.reason or "" for h in spec.hypotheses}
    deferred = {
        h.statement_id: f"{h.text} {reasons.get(h.statement_id, '')}"
        for h in hypotheses
        if h.status == "deferred"
    }
    comments = feedback.load(ctx, GATE) or []

    def check(out: RegistryOut, final: bool) -> list[str]:
        problems: list[str] = []
        given = {s.statement_id: s for s in out.statements}
        for sid, s in seeds.items():
            got = given.get(sid)
            if got is None:
                problems.append(f"word the fixed statement {sid}")
            elif (got.type, got.status) != (s.type, s.status):
                problems.append(f"{sid} keeps its type {s.type} and status {s.status}")
        for s in out.statements:
            where = f"statement {s.statement_id}"
            problems += frame.text_problems(where, s.text)
            problems += [f"{where}: {p}" for p in typed_verdict_problems(s.text, frame.ledger)]
            if s.statement_id in seeds:
                continue
            prefix = NEW_PREFIX.get(s.type)
            if prefix is None or not re.fullmatch(rf"{prefix}\d+", s.statement_id):
                problems.append(
                    f"{where}: a new {s.type} is named {prefix or '?'}<n>; "
                    f"new statements are only {sorted(NEW_PREFIX)}"
                )
            bad = [k for k in s.sources if k not in frame.keys]
            if bad:
                problems.append(f"{where}: {bad} are not verified sources")
            if s.type == "gap" and s.status != "blocked":
                for hid, words in deferred_gap(s.text, asked, deferred).items():
                    problems.append(
                        f"{where}: it is worded from {hid}, which this study deferred "
                        f"({', '.join(words)}): a gap is the condition the question asks about "
                        "and the main point resolves (The Craft of Research, 16.4); what the "
                        f"study left untested is a limitation, stated as LIM-{hid}"
                    )
            if s.type == "gap" and not frame.cards and s.status != "blocked":
                problems.append(
                    f"{where}: no gap without literature cards: what prior studies leave open is "
                    "written by the authors"
                )
            elif (
                s.type in ("gap", "background")
                and frame.cards
                and not s.sources
                and s.status != "blocked"
            ):
                problems.append(f"{where}: a {s.type} cites at least one verified source")
            if (
                s.type == "conclusion"
                and s.status != "blocked"
                and not any(given.get(x) and given[x].type == "finding" for x in s.links_from)
            ):
                problems.append(f"{where}: a conclusion links from at least one finding")
            if (
                s.type == "implication"
                and s.status != "blocked"
                and not any(given.get(x) and given[x].type == "conclusion" for x in s.links_from)
            ):
                problems.append(f"{where}: an implication links from a conclusion")
            if s.status == "blocked" and not (s.blocked_reason or "").strip():
                problems.append(f"{where}: a blocked statement says why")
            bad_keys = [k for k in s.keys if k not in frame.ledger]
            if bad_keys:
                problems.append(f"{where}: {bad_keys} are not ledger keys")
        unknown = sorted({x for s in out.statements for x in s.links_from} - set(given))
        if unknown:
            problems.append(f"links from unknown statements {unknown}")
        return problems

    out, left = ask(
        ctx,
        f"statements-{len(comments)}",
        role="stage",
        system=STATEMENTS,
        task={
            "kind": "statements",
            "fixed": [s.model_dump(mode="json", exclude={"origin"}) for s in seeds.values()],
            "obligations": [o.as_json() for o in evidence.obligations],
            "ceiling": ceiling.model_dump(mode="json"),
            "study": brief(evidence, case_of(ctx)),
            "ledger": ledger_lines(evidence),
            "sources": sources_brief(frame.sources),
            "literature_cards": frame.cards,
            "researcher_comments": comments,
        },
        schema=RegistryOut,
        check=check,
    )
    registry: dict[str, Statement] = dict(seeds)
    for s in out.statements:
        if s.statement_id in seeds:
            fixed = seeds[s.statement_id]
            registry[s.statement_id] = fixed.model_copy(
                update={
                    # Code's own wording of what it computed or ruled stays as code wrote it.
                    "text": fixed.text if s.statement_id in worded else s.text,
                    "keys": list(
                        dict.fromkeys(fixed.keys + [k for k in s.keys if k in frame.ledger])
                    ),
                    "sources": [k for k in s.sources if k in frame.keys],
                    "links_from": list(
                        dict.fromkeys(
                            fixed.links_from
                            + [
                                x
                                for x in s.links_from
                                if x in seeds or x in {o.statement_id for o in out.statements}
                            ]
                        )
                    ),
                }
            )
        else:
            status = s.status
            if s.type in ("conclusion", "implication") and status != "blocked":
                status = "proposed"
            if s.type in ("gap", "background") and status != "blocked":
                status = "established"
            if s.type == "limitation" and status != "blocked":
                status = "bounded"
            registry[s.statement_id] = Statement(
                statement_id=s.statement_id,
                type=s.type,
                status=status,
                text=s.text,
                keys=[k for k in s.keys if k in frame.ledger],
                sources=[k for k in s.sources if k in frame.keys],
                links_from=s.links_from,
                origin="model",
                blocked_reason=s.blocked_reason,
            )
    # What the ceiling forbids is blocked, whoever wrote it.
    for sid, s in list(registry.items()):
        if s.type not in ("conclusion", "implication") or s.status == "blocked":
            continue
        reason = None
        if ceiling.causes == "never" and CAUSAL.search(s.text):
            reason = "a causal claim the study design cannot carry"
        elif sites <= 1 and WIDER.search(s.text):
            reason = "a claim beyond the one site the record covers"
        elif ceiling.strength == "none":
            reason = "the data report is blocked, so nothing may be concluded"
        if reason:
            registry[sid] = s.model_copy(update={"status": "blocked", "blocked_reason": reason})

    decisions = []
    asked = 0
    for s in list(registry.values()):
        if s.type != "finding" or s.status != "inconclusive" or asked >= 3:
            continue
        asked += 1
        answer = ctx.ask(
            f"What is {s.statement_id} ({s.hypothesis_id}, an inconclusive result)?",
            [
                AskOption(
                    id="finding",
                    label="A finding with an inconclusive result, in Results with its interval",
                ),
                AskOption(id="limitation", label="A limitation, in Limitations"),
            ],
            "finding",
            f"It answers {s.hypothesis_id} directly; a result that shows no clear difference is "
            "still a result.",
            action="axis_outcome",
        )
        decisions.append(
            {
                "stop": "K03",
                "statement": s.statement_id,
                "answer": answer.option_id,
                "by": answer.by,
            }
        )
        if answer.option_id == "limitation":
            registry[s.statement_id] = s.model_copy(
                update={"type": "limitation", "status": "bounded"}
            )
    links = [
        {"from": x, "to": s.statement_id}
        for s in registry.values()
        for x in s.links_from
        if x in registry
    ]
    blocked = [s for s in registry.values() if s.status == "blocked"]
    counts: dict[str, int] = {}
    for s in registry.values():
        counts[s.type] = counts.get(s.type, 0) + 1
    stage_event(
        ctx,
        "statements_labelled",
        {"statements": len(registry), "by_type": counts, "blocked": len(blocked)},
        summary=f"Labelled {len(registry)} statements; {len(blocked)} blocked by the ceiling",
    )
    return StepResult(
        outputs={
            REGISTRY: {"statements": [s.model_dump(mode="json") for s in registry.values()]},
            LIFECYCLE: {"links": links},
            DECISIONS: {"decisions": decisions},
        },
        gaps=[f"statements: {p}" for p in left],
    )
