"""S01 Standard Data Report: lay the record into the standard frame, link each hypothesis to its
analysis, results and runs, compare the runs with the plan, and set the claim ceiling. The Data
Steward writes the field values; code derives the profile, applies the frame's rules and sets
the ceiling, so nobody types a status or a ceiling by hand."""

from __future__ import annotations

from logos_engine import AskOption, RunContext, StepError, StepResult
from logos_engine.context import OptionFact
from pydantic import BaseModel, Field

from logos_writing.desk import essentials
from logos_writing.evidence import question_scope
from logos_writing.frame import (
    FIELD,
    FIELDS,
    StudyProfile,
    check_record,
    derive_profile,
    present_and_partial,
    spans_years,
)
from logos_writing.paper import typed_verdict_problems
from logos_writing.parallel import side_by_side
from logos_writing.prompts import DATA_REPORT
from logos_writing.question_reading import QUESTION_TABLE, read_question
from logos_writing.rows_reading import LEFT_OUT_ROWS, read_left_out
from logos_writing.sources import verified
from logos_writing.steps.common import (
    CLAIM_CEILING,
    DECISIONS,
    LINK_CHAIN,
    all_sources,
    ask,
    bank_frame_of,
    brief,
    case_of,
    frame_of,
    ledger_lines,
    research_decision,
    sources_brief,
    stage_event,
)
from logos_writing.steps.common import (
    DATA_REPORT as REPORT,
)
from logos_writing.steps.draft import neutralize
from logos_writing.steps.threats import THREATS_READ, record_threats

NOT_STATED = "Not stated in the record"


class FieldValue(BaseModel):
    field_id: str
    value: str = Field(min_length=1)


class NotApplicable(BaseModel):
    field_id: str
    reason: str = Field(min_length=1)


#: How many fields of the frame one call fills.
FIELDS_A_CALL = 9


class ReportOut(BaseModel):
    values: list[FieldValue]
    na: list[NotApplicable] = Field(default_factory=list)
    time: bool = Field(description="The data carry an order in time a model could exploit")
    time_reason: str = Field(min_length=1)


def rest_kept(out: ReportOut, before: ReportOut | None) -> list[str]:
    """An answer that came back need give only the fields it changes: each field it leaves out
    stays as it was given. In COIL's sixth run five parts of the frame were written again whole
    (16 s each) for one or two fields."""
    if before is not None:
        given = {v.field_id for v in out.values} | {n.field_id for n in out.na}
        out.values += [v for v in before.values if v.field_id not in given]
        out.na += [n for n in before.na if n.field_id not in given]
    return []


def link_chain(pkg, evidence) -> list[dict]:
    """Each hypothesis to its analyses, comparisons, runs and traces, read from the package."""
    jobs = {j.job_id: j for j in pkg.design.jobs}
    runs = {r.run_id: r for r in pkg.execution.runs}
    traces = {a.run_id: a.artifact_id for a in pkg.artifacts if a.run_id and a.kind == "trace"}
    verdicts = {j.hypothesis_id: j for j in evidence.judgements}
    chain = []
    for h in pkg.protocol.specification.hypotheses:
        analyses = [a for a in pkg.analyses() if h.hypothesis_id in a.hypothesis_ids]
        comparisons = [
            c for c in pkg.results.comparisons if c.analysis_id in {a.analysis_id for a in analyses}
        ]
        run_ids = sorted({r for c in comparisons for r in c.run_ids})
        chain.append(
            {
                "hypothesis_id": h.hypothesis_id,
                "status": h.status,
                "verdict": verdicts[h.hypothesis_id].verdict
                if h.hypothesis_id in verdicts
                else None,
                "analyses": [a.analysis_id for a in analyses],
                "comparisons": [c.comparison_id for c in comparisons],
                "runs": [
                    {
                        "run_id": r,
                        "treatment": jobs[runs[r].job_id].treatment_id,
                        "seed": jobs[runs[r].job_id].seed,
                        "trace": traces.get(r),
                    }
                    for r in run_ids
                    if r in runs and runs[r].job_id in jobs
                ],
                "linked": bool(analyses and comparisons and run_ids) or h.status == "deferred",
            }
        )
    for a in pkg.analyses():
        if not a.hypothesis_ids:
            chain.append(
                {
                    "analysis_id": a.analysis_id,
                    "class": "planned secondary" if a.secondary else a.analysis_class,
                    "added_after_lock": a in pkg.results.added_analyses,
                    "comparisons": [
                        c.comparison_id
                        for c in pkg.results.comparisons
                        if c.analysis_id == a.analysis_id
                    ],
                    "descriptives": [
                        d.descriptive_id
                        for d in pkg.results.descriptives
                        if d.analysis_id == a.analysis_id
                    ],
                }
            )
    return chain


def scope_decision(ctx: RunContext, pkg, reading: dict | None) -> dict | None:
    """The part of the question the study answers: a question that asks a kind of claim no
    confirmatory analysis answers (``reading``: the question read against the bank's claim types
    and metric entries) is sent back to the design or written with what it answers said plainly.
    Sending back is the researcher's to choose, and is recommended when no analysis at all
    answers that part. None when nothing is to decide."""
    from logos_writing.question_reading import open_parts, unanswered

    scope = question_scope(pkg, reading)
    if scope is None:
        return None
    asked = open_parts(reading)
    measured = bool(scope.requires)
    locked = [a.analysis_id for a in pkg.analyses() if a.analysis_class == "confirmatory"]
    explored = [k for group in scope.requires for k in group]
    rests = [*locked, *explored]
    facts = [
        OptionFact(
            name="parts of the question no confirmatory analysis answers",
            value=len(unanswered(reading)),
            ref="data_report/QuestionTable.json",
        ),
        OptionFact(
            name="analyses added after the lock that address them",
            value=len(explored),
            ref=", ".join(explored),
        ),
        OptionFact(name="confirmatory analyses locked", value=len(locked), ref=", ".join(locked)),
    ]
    options = [
        AskOption(
            id="write",
            label="Write the paper, saying which part of the question it answers"
            + (
                f": {asked} only by analyses added after the lock, as exploratory"
                if measured
                else f": {asked} is not answered"
            ),
            description="The Introduction and the Limitations say what the locked analyses "
            "answer; "
            + (
                "the results of those analyses are reported as exploratory and raise no claim"
                if measured
                else f"the paper makes no claim on {asked}"
            ),
            source_refs=rests,
            facts=facts,
        ),
        AskOption(
            id="send_back",
            label="Send the study back to the experiment design to plan an analysis that "
            f"answers {asked}, before the paper is written",
            description="Writing stops here; the design plans and locks an analysis that "
            "answers it, and the study runs again before a paper is written",
            source_refs=locked,
            facts=facts,
        ),
    ]
    return research_decision(
        ctx,
        "D-scope",
        f"The question asks {asked}, but no confirmatory analysis answers that part of it. How "
        "should the paper go on?",
        options,
        "write" if measured else "send_back",
        scope.what,
        researchers_own=not measured,
    )


def run(ctx: RunContext) -> StepResult:
    frame = frame_of(ctx, frozen=False)
    pkg = frame.evidence.pkg
    case = case_of(ctx)
    sources = all_sources(ctx)
    cite_only = sum(1 for s in verified(sources) if not s.abstract)
    derived = derive_profile(pkg, cite_only, frame.bank_metrics)
    # The fields whose fact code reads from the record: the report never calls it unstated.
    facts = {e.item: e.value for e in essentials(pkg)}
    stated = {
        field: facts.get(item)
        for field, item in (
            ("D.3", "how the hyperparameters were chosen"),
            ("E.1", "on which data each preprocessing step was fitted"),
        )
        if facts.get(item) and facts.get(item) != "none"
    }

    def check(out: ReportOut, ids: list[str]) -> list[str]:
        given = [v.field_id for v in out.values] + [n.field_id for n in out.na]
        problems = []
        unknown = sorted(set(given) - set(ids))
        if unknown:
            problems.append(f"field ids that are not of the frame given {unknown}")
        missing = [i for i in ids if i not in given]
        if missing:
            problems.append(f"give a value or a not-applicable reason for {missing}")
        twice = sorted({i for i in given if given.count(i) > 1})
        if twice:
            problems.append(f"fields given twice: {twice}")
        for v in out.values:
            problems += frame.text_problems(f"field {v.field_id}", v.value, reader=False)
            problems += [
                f"field {v.field_id}: {p}" for p in typed_verdict_problems(v.value, frame.ledger)
            ]
            if v.field_id in stated and NOT_STATED in v.value:
                problems.append(
                    f"field {v.field_id}: the record states it ({stated[v.field_id]}): say it, "
                    f'never "{NOT_STATED}"'
                )
        return problems

    study = {
        "study": brief(frame.evidence, case),
        "ledger": ledger_lines(frame.evidence),
        "provenance": pkg.provenance.model_dump(mode="json"),
        "artifacts": [
            a.model_dump(mode="json", include={"artifact_id", "kind", "uri", "included"})
            for a in pkg.artifacts
        ],
        "figures": [
            {"figure_id": f.figure_id, "title": f.title, "rows": len(f.rows)} for f in pkg.figures
        ],
        "sources": sources_brief(verified(sources)),
        "quarantined": [s.citation for s in sources if s.status != "verified"],
    }

    def part(k: int, fields: list):
        mine = [f.id for f in fields]
        return lambda: ask(
            ctx,
            f"data-report-{k}",
            role="stage",
            system=DATA_REPORT,
            task={
                "kind": "data_report",
                **study,
                "frame": [
                    {
                        "field_id": f.id,
                        "label": f.label,
                        "level": f.level,
                        "asked_by": list(f.std),
                        "becomes": f.to,
                    }
                    for f in fields
                ],
            },
            schema=ReportOut,
            check=lambda out, final: check(out, mine),
            whole=rest_kept,
        )

    # What the question asks, read against the bank's claim types, and which analyses answer
    # each kind, read against the bank's metric entries: a kind no confirmatory analysis
    # answers is the part of the question the locked plan leaves unanswered.
    bank = bank_frame_of(ctx)
    claim_types = list((bank.collections.get("claim-types") if bank else None) or [])
    # A field says what the record states of it, whatever the other fields say: the frame is
    # filled in parts, at once, beside the reading of the question (one call over its 51 fields
    # took 107 s of I16's run). The order in time is judged once, with the first part.
    parts = [FIELDS[n : n + FIELDS_A_CALL] for n in range(0, len(FIELDS), FIELDS_A_CALL)]
    # The threats to validity are read beside them: they rest on the record alone, and read in the
    # step of the statements they kept every statement waiting (42 s of COIL run 8e6e2995).
    reading, threats, left_out_rows, *reports = side_by_side(
        ctx,
        [
            lambda: read_question(ask, ctx, pkg, claim_types, frame.bank_metrics),
            lambda: record_threats(ctx, frame.evidence),
            lambda: read_left_out(ask, ctx, pkg),
            *(part(k, x) for k, x in enumerate(parts, 1)),
        ],
    )
    out = reports[0][0].model_copy(
        update={
            "values": [v for x, _ in reports for v in x.values],
            "na": [n for x, _ in reports for n in x.na],
        }
    )
    left = [p for _, x in reports for p in x]
    # A mark that still points nowhere after the last try is shown as untraced, never kept as if
    # it printed a value of the record; the field then counts as partial.
    values = {v.field_id: neutralize(v.value, frame) for v in out.values if v.field_id in FIELD}
    na = {n.field_id: n.reason for n in out.na if n.field_id in FIELD}
    # A population stated over several years has an order in time, whatever the judgement says:
    # the same package always gives the same profile.
    years = spans_years(pkg.protocol.specification.population)
    profile = StudyProfile(**derived.facts, time=out.time or years)  # type: ignore[arg-type]
    why = {
        **derived.why,
        "time": out.time_reason
        + (" The population is stated over several years." if years and not out.time else ""),
    }
    result = check_record(values, na, profile)

    decisions = []
    left_out: list[str] = []
    added = [a.analysis_id for a in pkg.results.added_analyses]
    if added:
        # the student reads what each analysis estimates (its columns), not an id such as
        # ``cand-g2|g3|>0``; two analyses with one estimand are told apart by their comparison
        estimands = [a.estimand for a in pkg.results.added_analyses]
        said = [
            f"{a.estimand} ({a.comparison})" if estimands.count(a.estimand) > 1 else a.estimand
            for a in pkg.results.added_analyses
        ]
        names = ", ".join(s or i for s, i in zip(said, added, strict=True))
        answer = ctx.ask(
            f"{names} {'was' if len(added) == 1 else 'were'} not in the plan. Keep "
            f"{'it' if len(added) == 1 else 'them'} exploratory?",
            [
                AskOption(id="keep", label=f"Keep {names} as exploratory: a note, never a finding"),
                AskOption(id="leave", label=f"Leave {names} out of the paper"),
            ],
            "keep",
            "An analysis added after the lock may only be an exploratory note; leaving it out "
            "hides a result the package reports.",
        )
        decisions.append(
            {
                "stop": "K01",
                "question": f"Keep {names} exploratory?",
                "answer": answer.option_id,
                "by": answer.by,
            }
        )
        if answer.option_id == "leave":
            left_out = added
    decided = scope_decision(ctx, pkg, reading)
    if decided is not None:
        decisions.append(decided)
        if decided["answer"] == "send_back":
            raise StepError(
                "SEND_BACK_TO_DESIGN",
                "The researcher sent the study back: the question asks what no confirmatory "
                "analysis answers. Send the run back to the experiment design to plan one, then "
                "write the paper.",
            )

    gaps = [f"data report: {p}" for p in left]
    if result.blocked:
        gaps.append(
            "the data report is blocked, so no finding may be claimed: "
            + "; ".join(f"{r.field} {r.text}" for r in result.findings if r.status == "bad")
        )
    counts = {
        s: sum(v == s for v in result.status.values())
        for s in ("ok", "partial", "warn", "bad", "na")
    }
    fields = [
        {
            "field_id": f.id,
            "label": f.label,
            "level": f.level,
            "asked_by": list(f.std),
            "becomes": f.to,
            "value": values.get(f.id, ""),
            "na": na.get(f.id),
            "status": result.status.get(f.id, "na"),
        }
        for f in FIELDS
    ]
    present, partial = present_and_partial(fields)
    stage_event(
        ctx,
        "data_report_ready",
        {"fields": counts, "ceiling": result.ceiling.strength, "blocked": result.blocked},
        summary=f"Data report: {present} of {len(fields)} fields present, {partial} partial, "
        f"{counts['bad']} blocking; findings may at most “{result.ceiling.strength}”",
    )
    lock = pkg.protocol.lock
    return StepResult(
        outputs={
            REPORT: {
                "profile": profile.model_dump(mode="json"),
                "profile_reasons": why,
                "fields": fields,
                "rules": [r.model_dump(mode="json") for r in result.findings],
                "plan_vs_runs": {
                    "locked_at": lock.frozen_at.isoformat() if lock and lock.dated else None,
                    "first_run_at": pkg.execution.started_at.isoformat(),
                    "deviations": [
                        {"deviation_id": d.deviation_id, "planned": d.planned, "ran": d.ran}
                        for d in pkg.protocol.deviations
                    ],
                },
            },
            CLAIM_CEILING: {
                "ceiling": result.ceiling.model_dump(mode="json"),
                "blocked": result.blocked,
            },
            LINK_CHAIN: {"chain": link_chain(pkg, frame.evidence)},
            DECISIONS: {"decisions": decisions, "left_out_analyses": left_out},
            QUESTION_TABLE: reading,
            THREATS_READ: threats,
            **({LEFT_OUT_ROWS: left_out_rows} if left_out_rows else {}),
        },
        gaps=gaps,
    )
