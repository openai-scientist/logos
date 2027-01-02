"""S02 Evidence Ledger & Research Readiness: index every value and every quotable sentence,
recompute what the package lets code recompute, list what is missing, and ask whether to start
writing.

The package holds the observations of every run; what it computes from them (means over runs,
estimates averaged over seeds, the data of each figure) is recomputed here and compared. The raw
traces stay outside the object; they are named by their checksums, which the package verified.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

from logos_engine import AskOption, RunContext, StepError, StepResult

from logos_writing import craft
from logos_writing.exhibits import exhibits_file
from logos_writing.frame import present_and_partial
from logos_writing.in_english import IN_ENGLISH
from logos_writing.paper import source_spans
from logos_writing.render import cited_as, reference_markdown
from logos_writing.sources import Source
from logos_writing.steps.common import (
    DATA_REPORT,
    DECISIONS,
    EVIDENCE_LEDGER,
    EXHIBITS,
    INTAKE_ISSUES,
    READINESS,
    all_sources,
    evidence_of,
    frame_of,
    stage_event,
)
from logos_writing.tokens import printed

TOLERANCE = 5e-4


def _own_series(figure, comparisons, records) -> bool:
    """Whether ``figure`` is a series computed for the figure itself: it names no comparison,
    descriptive or observation of the package and no row names a node or a comparison. The points
    of a calibration curve are its own: the records it names are the intercepts and slopes that
    sum the curves up (the first paper on three studies: three figures "MISMATCH", each point of
    them the one its study's package holds)."""
    if figure.kind == "calibration":
        return True
    named = [sid for sid in figure.source_ids if sid in comparisons or sid in records]
    return not named and not any(r.get("node_id") or r.get("comparison_id") for r in figure.rows)


def not_recomputed(pkg) -> list[str]:
    """The figures no record of the package holds the rows of, so none of their values is
    recomputed here: the reader is told, not shown them as checked."""
    comparisons = {c.comparison_id for c in pkg.results.comparisons}
    records = {o.observation_id for o in pkg.results.observations} | {
        d.descriptive_id for d in pkg.results.descriptives
    }
    return [f.figure_id for f in pkg.figures if _own_series(f, comparisons, records)]


def recompute(pkg) -> list[dict]:
    """Every value the package computes from its own records, computed again."""
    out = []
    obs: dict[tuple[str, str], list[float]] = defaultdict(list)
    job = {j.job_id: j for j in pkg.design.jobs}
    treatment = {
        r.run_id: job[r.job_id].treatment_id for r in pkg.execution.runs if r.job_id in job
    }
    by_run = {
        (o.run_id, o.metric_id): o.value for o in pkg.results.observations if o.value is not None
    }
    for (run_id, metric), value in by_run.items():
        obs[(treatment.get(run_id, ""), metric)].append(value)
    for d in pkg.results.descriptives:
        if d.metric_id and d.run_ids and d.analysis_id is None:
            values = [by_run[(r, d.metric_id)] for r in d.run_ids if (r, d.metric_id) in by_run]
            if len(values) == len(d.run_ids):
                again = mean(values)
                out.append(
                    {
                        "record": d.descriptive_id,
                        "what": "mean of its runs",
                        "package": d.value,
                        "recomputed": round(again, 6),
                        "match": abs(again - d.value) <= 1e-3,
                    }
                )
    for c in pkg.results.comparisons:
        if c.per_seed:
            again = mean(c.per_seed)
            out.append(
                {
                    "record": c.comparison_id,
                    "what": "mean of the per-seed estimates",
                    "package": c.estimate,
                    "recomputed": round(again, 6),
                    "match": abs(again - c.estimate) <= TOLERANCE,
                }
            )
    comparisons = {c.comparison_id: c for c in pkg.results.comparisons}
    observations = {o.observation_id: o for o in pkg.results.observations}
    descriptives = {d.descriptive_id: d for d in pkg.results.descriptives}
    nodes = {
        n.get("node_id"): n
        for n in ((pkg.model_extra or {}).get("research_tree") or {}).get("nodes") or []
    }
    records = {**observations, **descriptives}
    for f in pkg.figures:
        # A figure that names no comparison, descriptive or observation (the richer sets name the
        # hypothesis they describe) is a series computed for the figure itself: no record of the
        # package holds its rows, so there is nothing to match them against.
        named = [sid for sid in f.source_ids if sid in comparisons or sid in records]
        if _own_series(f, comparisons, records):
            continue
        matched = 0
        for row in f.rows:
            numbers = [v for v in row.values() if isinstance(v, int | float)]
            if row.get("node_id"):
                # a chosen direction is a node of the research tree: its estimate is the record
                value = ((nodes.get(row["node_id"]) or {}).get("estimate") or {}).get("value")
                found = [value]
            elif row.get("comparison_id") in comparisons:
                found = [comparisons[row["comparison_id"]].estimate]
            else:
                found = [
                    getattr(comparisons[sid], "estimate", None)
                    if sid in comparisons
                    else getattr(records.get(sid), "value", None)
                    for sid in named
                ]
            if any(
                value is not None and any(abs(v - value) <= TOLERANCE for v in numbers)
                for value in found
            ):
                matched += 1
        out.append(
            {
                "record": f.figure_id,
                "what": "rows found in the records it names",
                "package": len(f.rows),
                "recomputed": matched,
                "match": matched == len(f.rows),
            }
        )
    return out


def spans(sources: list[Source]) -> list[dict]:
    """Each sentence a verified source states, quotable with its place: the sentences the
    statements and the plan rest on."""
    return source_spans(sources)


def ledger_body(ctx: RunContext) -> dict:
    """What code builds of the evidence ledger from the package and the sources: every value
    the paper may print, every quotable source sentence, the references, the recomputed values
    and what the paper cannot use."""
    frame = frame_of(ctx, frozen=False)
    # A cited card paper rests on its card's sentences, as the statements quote it.
    quoted = {s.key: s for s in frame.sources}
    sources = [quoted.get(s.key, s) for s in all_sources(ctx)]
    return {
        "ledger": [
            {"key": k, "printed": printed(frame.ledger, k), "label": e.label, "record": e.source}
            for k, e in frame.ledger.items()
        ],
        "spans": spans(sources),
        "references": [
            {
                "key": s.key,
                "status": s.status,
                "via": s.via,
                "title": s.title,
                "cited_as": cited_as(s),
                # The entry of the reference list, as the printed paper writes it.
                "reference": reference_markdown(s),
                "doi": s.doi,
                "url": s.url,
                "reason": s.reason,
                "quotable": not s.unreadable,
            }
            for s in sources
        ],
        "recomputed": recompute(frame.evidence.pkg),
        "not_recomputed": not_recomputed(frame.evidence.pkg),
        "missing": ctx.read_json("intake", INTAKE_ISSUES)["issues"],
    }


def run(ctx: RunContext) -> StepResult:
    sources = all_sources(ctx)
    body = ledger_body(ctx)
    quotes, checks, cannot = body["spans"], body["recomputed"], body["missing"]
    ledger, references = body["ledger"], body["references"]
    report = ctx.read_json("data_report", DATA_REPORT)
    blocked_fields = [f for f in report["fields"] if f["status"] == "bad"]
    present, partial = present_and_partial(report["fields"])
    mismatched = [c for c in checks if not c["match"]]
    summary = [
        (
            "ok" if not blocked_fields else "bad",
            f"{present} of {len(report['fields'])} data report fields present, {partial} partial",
        ),
        (
            "ok" if not mismatched else "warn",
            f"{len(checks) - len(mismatched)} of {len(checks)} computed values match on recompute",
        ),
        ("ok", f"{len(ledger)} ledger values, {len(quotes)} quotable source sentences"),
    ]
    if body["not_recomputed"]:
        summary.append(
            (
                "warn",
                "not recomputed, no record of the package holds their rows: "
                + ", ".join(body["not_recomputed"]),
            )
        )
    english = ctx.read_json("intake", IN_ENGLISH)["texts"]
    summary += [("ok", f'"{t["original"]}" is written as "{t["english"]}"') for t in english]
    quarantined = [s for s in sources if s.status != "verified"]
    if quarantined:
        summary.append(
            (
                "warn",
                f"{len(quarantined)} reference(s) not cited: "
                + "; ".join(f"{s.key} ({s.reason})" for s in quarantined),
            )
        )
    for item in cannot:
        if item["kind"] == "missing_item":
            summary.append(("bad", f"blocked: {item['id']}, {item['why']}"))
        elif item["kind"] == "deferred_hypothesis":
            summary.append(("warn", f"not argued, deferred: {item['id']}, {item['why']}"))
    readiness = (
        "\n".join(
            [
                "# Research readiness",
                "",
                *[f"- **{s}** {t[:1].upper() + t[1:]}" for s, t in summary],
                "",
                "## Recomputed",
                "",
                *[
                    f"- {c['record']}: {c['what']}, {'match' if c['match'] else 'MISMATCH'}"
                    for c in checks
                ],
            ]
        )
        + "\n"
    )

    shown = "\n".join(f"- {s} {t[:1].upper() + t[1:]}" for s, t in summary)
    answer = ctx.ask(
        f"Start writing from this record?\n{shown}" if shown else "Start writing from this record?",
        [
            AskOption(id="go", label="Start from this record, and nothing else"),
            AskOption(id="hold", label="Hold until the record is completed"),
        ],
        "go",
        "; ".join(t for _, t in summary[:4]),
        # the researcher starts the paper from what they read: the readiness lines stay whole
        preserve_prompt=True,
    )
    if answer.option_id == "hold":
        raise StepError(
            "RECORD_HELD",
            "The researcher held the paper until the record is completed: "
            + (answer.text or "no reason given"),
        )
    gaps = [
        f"recomputed {c['record']} ({c['what']}) does not match the package" for c in mismatched
    ]
    stage_event(
        ctx,
        "ledger_ready",
        {
            "values": len(ledger),
            "spans": len(quotes),
            "recomputed": len(checks),
            "mismatched": len(mismatched),
            "references": len(references),
        },
        summary=f"Ledger: {len(ledger)} values, {len(quotes)} source sentences; "
        f"{len(checks) - len(mismatched)} of {len(checks)} recomputed values match",
    )
    return StepResult(
        outputs={
            EVIDENCE_LEDGER: body,
            EXHIBITS: exhibits_file(
                evidence_of(ctx), lambda t: craft.respell(t, ctx.settings.spelling)
            ),
            READINESS: readiness,
            DECISIONS: {
                "decisions": [
                    {
                        "stop": "G0",
                        "question": "Start writing from this record?",
                        "answer": answer.option_id,
                        "by": answer.by,
                    }
                ]
            },
        },
        gaps=gaps,
    )
