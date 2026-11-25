"""The supplementary material, the model card and the datasheet: written by code from the
record, so a reviewer can check every run, group, grid, plan, deviation and environment the
paper rests on. A field the record does not hold stays a placeholder for the authors.

The model card follows the sections of Mitchell et al., "Model Cards for Model Reporting"
(FAT* 2019); the datasheet those of Gebru et al., "Datasheets for Datasets" (Communications of
the ACM, 2021).
"""

from __future__ import annotations

from collections.abc import Callable

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import Evidence
from logos_writing.limit_weighing import ASIDE_TABLE
from logos_writing.tokens import render
from logos_writing.verbalize import SUPPLEMENTARY

TO_COMPLETE = "[[To be completed by the authors: {}]]"
#: A group this small is labelled as such where its results are shown.
SMALL_GROUP = 30
#: Each supplementary table, as the text names it.
TABLES = SUPPLEMENTARY


def _table(header: list[str], rows: list[list[object]]) -> list[str]:
    def cell(x: object) -> str:
        return "" if x is None else str(x).replace("|", "/").replace("\n", " ")

    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *["| " + " | ".join(cell(x) for x in r) + " |" for r in rows],
    ]


def _num(x: float | None) -> str:
    return "" if x is None else f"{x:.4f}"


def s1(pkg: ExperimentResultPackage) -> list[str]:
    jobs = {j.job_id: j for j in pkg.design.jobs}
    runs = {r.run_id: r for r in pkg.execution.runs}
    rows = []
    for o in pkg.results.observations:
        run = runs.get(o.run_id)
        job = jobs.get(run.job_id) if run else None
        rows.append(
            [
                o.run_id,
                job.treatment_id if job else "",
                job.seed if job else "",
                job.split_id if job else "",
                o.metric_id,
                _num(o.value),
                o.status,
            ]
        )
    return _table(["Run", "Treatment", "Seed", "Split", "Metric", "Value", "Status"], rows)


def s2(pkg: ExperimentResultPackage) -> list[str]:
    exploratory = {a.analysis_id for a in pkg.analyses() if a.analysis_class == "exploratory"}
    rows = [
        [
            d.label,
            d.metric_id or "",
            _num(d.value),
            d.n if d.n is not None else "",
            ("small group; " if d.n is not None and d.n < SMALL_GROUP else "")
            + ("exploratory" if d.analysis_id in exploratory else "planned"),
        ]
        for d in pkg.results.descriptives
        if d.analysis_id and d.n is not None
    ]
    if not rows:
        return ["The record holds no results by group."]
    return _table(["Group", "Metric", "Value", "n", "Note"], rows) + [
        "",
        f"A group of fewer than {SMALL_GROUP} is marked small: its value moves much with a few "
        "cases.",
    ]


def s3(pkg: ExperimentResultPackage) -> list[str]:
    spec = pkg.protocol.specification
    models = _table(
        ["Treatment", "Role", "Model", "Inputs", "Grid"],
        [
            [
                t.treatment_id,
                t.role,
                t.model,
                ", ".join(t.inputs),
                "; ".join(f"{k} ∈ {{{', '.join(map(str, v))}}}" for k, v in t.grid.items())
                or "fixed",
            ]
            for t in spec.treatments
        ],
    )
    inputs = _table(
        ["Group", "Name", "Columns", "Known at", "Used", "Note"],
        [
            [g.group_id, g.name, g.columns, g.known_at or "not documented", g.used, g.note or ""]
            for g in spec.inputs
        ],
    )
    return [*models, "", *inputs]


def s4(pkg: ExperimentResultPackage) -> list[str]:
    lock = pkg.protocol.lock
    rows = [
        [
            a.analysis_id,
            a.analysis_class,
            ", ".join(a.hypothesis_ids),
            a.estimand,
            a.comparison,
            a.method,
            a.interval or "",
            a.unit_of_analysis,
            a.multiplicity or "",
            (
                f"{a.decision.direction} than {a.decision.null_value}"
                + (f", by at least {a.decision.min_effect}" if a.decision.min_effect else "")
            )
            if a.decision
            else "",
        ]
        for a in pkg.protocol.specification.analyses
    ]
    return [
        f"Locked at {lock.frozen_at.isoformat()} by {lock.frozen_by} (plan version "
        f"{lock.ees_version}).",
        "",
        *_table(
            [
                "Analysis",
                "Class",
                "Hypotheses",
                "Estimand",
                "Comparison",
                "Method",
                "Interval",
                "Unit",
                "Multiplicity",
                "Decision rule",
            ],
            rows,
        ),
    ]


def s5(pkg: ExperimentResultPackage) -> list[str]:
    out: list[str] = []
    deviations = pkg.protocol.deviations
    if deviations:
        out += _table(
            ["Deviation", "Planned", "Ran", "Found", "Remediation", "Verdicts unchanged"],
            [
                [
                    d.deviation_id,
                    d.planned,
                    d.ran,
                    d.found,
                    d.remediation,
                    getattr(d.check, "verdicts_unchanged", "") if d.check else "",
                ]
                for d in deviations
            ],
        )
        checks = [
            [d.deviation_id, r.analysis_id, _num(r.estimate), _num(r.ci_low), _num(r.ci_high)]
            for d in deviations
            for r in (d.check.results if d.check else [])
        ]
        if checks:
            out += [
                "",
                *_table(
                    ["Deviation", "Analysis rerun as planned", "Estimate", "Low", "High"], checks
                ),
            ]
    else:
        out.append("The record states no deviation from the plan.")
    added = pkg.results.added_analyses
    out.append("")
    if added:
        out += _table(
            ["Analysis", "Added at", "Why", "Estimand", "Method"],
            [
                [a.analysis_id, a.added_at.isoformat(), a.reason, a.estimand, a.method]
                for a in added
            ],
        )
    else:
        out.append("No analysis was added after the lock.")
    return out


def s6(pkg: ExperimentResultPackage) -> list[str]:
    p = pkg.provenance
    rows = [
        *[
            [
                "Environment",
                e.environment_id,
                f"{e.runtime}; {e.packages} packages; {e.hardware}; os: {e.os or 'not stated'}",
                e.lockfile_sha256,
            ]
            for e in p.environments
        ],
        *[["Data", d.data_id, f"{d.name}, {d.version}", d.sha256] for d in p.data],
        *[["Code", c.code_id, c.command, c.sha256] for c in p.code],
        [
            "Plan",
            pkg.protocol.specification.ees_id,
            f"version {pkg.protocol.specification.version}",
            pkg.protocol.specification.sha256,
        ],
        ["Job matrix", pkg.design.matrix_id, pkg.design.generation_mode, pkg.design.sha256],
    ]
    return _table(["Kind", "Id", "What", "SHA-256"], rows)


BUILDERS: dict[str, Callable[[ExperimentResultPackage], list[str]]] = {
    "S1": s1,
    "S2": s2,
    "S3": s3,
    "S4": s4,
    "S5": s5,
    "S6": s6,
}


#: The columns of the comparison with prior studies.
PRIOR_COLUMNS = ["Study", "Data", "Population", "Outcome", "Metric", "Split", "Result"]


def aside_table(evidence: Evidence, aside: list[dict]) -> list[str]:
    """The limitations weighed at the lock as changing no claim: each in the record's words, why
    no claim changes, which way it would move the result, and what would resolve it."""
    labels = {k: k for k in evidence.ledger if k.startswith(("tab:", "fig:"))}

    def said(text: str) -> str:
        try:
            return render(text or "", evidence.ledger, labels, lambda keys: "; ".join(keys))
        except KeyError:
            return text or ""

    return _table(
        ["Limitation", "Why no claim changes", "Direction if it holds", "What would resolve it"],
        [
            [
                said(e.get("text", "")) or e["statement_id"],
                e["weight"].get("why"),
                e["weight"].get("direction"),
                e["weight"].get("remedy"),
            ]
            for e in aside
        ],
    )


def supplementary(
    evidence: Evidence, prior: list[list[str]] | None = None, aside: list[dict] = ()
) -> str:
    """``prior``: the prior studies set beside this one, from the literature cards (none when
    no card reached the run); ``aside``: the limitations weighed at the lock as changing no
    claim (``Frame.aside``), which the Limitations name by their table."""
    pkg = evidence.pkg
    lines = ["# Supplementary material", ""]
    for key, what in TABLES.items():
        lines += [
            f"## Supplementary Table {key}: {what[:1].upper()}{what[1:]}",
            "",
            *BUILDERS[key](pkg),
            "",
        ]
    n = len(TABLES)
    if aside:
        n += 1
        lines += [
            f"## {ASIDE_TABLE}: Limitations weighed as changing no claim",
            "",
            "Each was weighed against every claim of the paper before the paper was planned, and "
            "a second reader bore out that none would change. The Limitations discuss the others.",
            "",
            *aside_table(evidence, list(aside)),
            "",
        ]
    if prior and len(prior) > 1:
        n += 1
        cell = lambda x: x.replace("|", "/")  # noqa: E731
        lines += [
            f"## Supplementary Table S{n}: Prior studies compared with this study",
            "",
            "In the words of each study's own abstract; n/r: not reported on its card.",
            "",
            "| " + " | ".join(PRIOR_COLUMNS) + " |",
            "| " + " | ".join("---" for _ in PRIOR_COLUMNS) + " |",
            *["| " + " | ".join(cell(x) for x in row) + " |" for row in prior],
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"


def model_card(evidence: Evidence, intended: list[str], limits: list[str]) -> str:
    """``intended``: the statements of the model's intended use; ``limits``: of its limits."""
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    proposed = [t for t in spec.treatments if t.role == "proposed"]
    metrics = [m for m in spec.metrics]
    splits = pkg.design.randomization.splits
    main = [c for c in pkg.results.comparisons if c.role == "primary"]
    lines = [
        "# Model card",
        "",
        "## Model details",
        "",
        *[
            f"- {t.treatment_id}: {t.model} on input groups {', '.join(t.inputs)}; grid "
            + (
                "; ".join(f"{k} ∈ {{{', '.join(map(str, v))}}}" for k, v in t.grid.items())
                or "none"
            )
            for t in proposed
        ],
        f"- Developed by: {TO_COMPLETE.format('the authors and their institution')}",
        f"- Plan {spec.ees_id}, version {spec.version}, locked "
        f"{pkg.protocol.lock.frozen_at:%d %B %Y}",
        "",
        "## Intended use",
        "",
        f"- Purpose: {spec.objective}",
        *[f"- {x}" for x in intended],
        "",
        "## Factors",
        "",
        f"- Population: {spec.population}",
        *[f"- Unit: {u.name}, {u.definition}" for u in spec.units],
        "",
        "## Metrics",
        "",
        *[
            f"- {m.name}: {m.definition} ({m.direction} is better"
            + (", primary)" if m.primary else ")")
            for m in metrics
        ],
        "",
        "## Evaluation data",
        "",
        f"- {pkg.design.randomization.method}"
        + (
            f"; {len(splits)} splits of {splits[0].n_train} training and {splits[0].n_test} test "
            "records"
            if splits
            else ""
        ),
        "",
        "## Training data",
        "",
        "- See the datasheet.",
        "",
        "## Quantitative analyses",
        "",
        *[
            f"- {c.comparison_id} ({c.label}): {c.estimate:+.3f}"
            + (f" [{c.ci_low:.3f}, {c.ci_high:.3f}]" if c.ci_low is not None else "")
            for c in main
        ],
        "- Every run: Supplementary Table S1; by group: Supplementary Table S2.",
        "",
        "## Ethical considerations",
        "",
        f"- Personal data: {'yes' if any(d.personal_data for d in pkg.provenance.data) else 'no'}",
        "- "
        + TO_COMPLETE.format(
            "ethics approval or exemption, and how the people the data describe were informed"
        ),
        "",
        "## Caveats and recommendations",
        "",
        *[f"- {x}" for x in limits],
    ]
    return "\n".join(lines).rstrip() + "\n"


def datasheet(evidence: Evidence) -> str:
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    lines = ["# Datasheet", ""]
    for d in pkg.provenance.data:
        classes = ", ".join(f"{k}: {v}" for k, v in d.classes.items())
        facts = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in d.facts.items())
        lines += [
            f"## {d.name}",
            "",
            "### Motivation",
            "",
            f"- Used here for: {spec.objective}",
            f"- Created by and for: {TO_COMPLETE.format('who created the data set and why')}",
            "",
            "### Composition",
            "",
            f"- {d.rows} rows and {d.columns} columns; classes before exclusions: {classes}",
            f"- After the exclusion rule: {facts}",
            f"- Personal data: {'yes' if d.personal_data else 'no'}",
            "",
            "### Collection process",
            "",
            f"- {TO_COMPLETE.format('how and when the records were collected')}",
            "",
            "### Preprocessing, cleaning and labelling",
            "",
            f"- Exclusion rule: {spec.exclusion_rule}",
            "",
            "### Uses",
            "",
            f"- This study: {spec.question}",
            "",
            "### Distribution",
            "",
            f"- {d.version}; licence {d.license}; cited as {d.citation}; file {d.uri}; "
            f"SHA-256 {d.sha256}",
            "",
            "### Maintenance",
            "",
            f"- {TO_COMPLETE.format('who maintains the data set and how errors are reported')}",
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"
