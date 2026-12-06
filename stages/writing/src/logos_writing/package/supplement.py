"""The supplementary material, the model card and the datasheet: written by code from the
record, so a reviewer can check every run, group, grid, plan, deviation and environment the
paper rests on. A field the record does not hold stays a placeholder for the authors.

The model card follows the sections of Mitchell et al., "Model Cards for Model Reporting"
(FAT* 2019); the datasheet those of Gebru et al., "Datasheets for Datasets" (Communications of
the ACM, 2021).
"""

from __future__ import annotations

import re
from collections.abc import Callable

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import Evidence, part_words
from logos_writing.figures import SHARE_OF
from logos_writing.limit_weighing import ASIDE_TABLE
from logos_writing.tokens import render
from logos_writing.verbalize import SUPPLEMENTARY

TO_COMPLETE = "[[To be completed by the authors: {}]]"
#: A group this small is labelled as such where its results are shown.
SMALL_GROUP = 30
#: Each supplementary table, as the text names it.
TABLES = SUPPLEMENTARY
#: The labels of the plan's two versions and of its amendments, which the last check of the
#: document looks for when the plan was amended after the lock.
PLAN_LOCKED = "Plan as locked"
PLAN_NOW = "Plan as it stands"
AMENDMENTS_LABEL = "Amendments to the plan after the lock:"
#: The words over the table of input groups in Supplementary Table S3.
INPUTS_LABEL = "The groups of input columns, with when each is known:"
#: The title of the supplementary table of limits weighed as changing no claim.
ASIDE_TITLE = "Limitations weighed as changing no claim"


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
    """Each result by group with the count it is taken over, named as the record's unit names
    it ("share of dropouts": the dropouts of the group, never its rows), so the count is not read
    as the size of the group."""
    exploratory = {a.analysis_id for a in pkg.analyses() if a.analysis_class == "exploratory"}

    def taken_over(d) -> str:
        counted = d.unit.removeprefix(SHARE_OF) if d.unit.startswith(SHARE_OF) else ""
        return f"{d.n} {counted}".strip()

    rows = [
        [
            d.label,
            d.metric_id or "",
            _num(d.value),
            taken_over(d),
            ("small group; " if d.n < SMALL_GROUP else "")
            + ("exploratory" if d.analysis_id in exploratory else "planned"),
        ]
        for d in pkg.results.descriptives
        if d.analysis_id and d.n is not None
    ]
    if not rows:
        return ["The record holds no results by group."]
    return _table(["Group", "Metric", "Value", "Taken over", "Note"], rows) + [
        "",
        "Taken over: the cases each value is a share or a mean of. A value taken over fewer than "
        f"{SMALL_GROUP} is marked small: it moves much with a few cases.",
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
        ["Group", "Name", "Columns", "Column names", "Known at", "Used", "Note"],
        [
            [
                g.group_id,
                g.name,
                g.columns,
                ", ".join(g.column_names or []) or "not listed",
                g.known_at or "not documented",
                "yes" if g.used else "no",
                g.note or "",
            ]
            for g in spec.inputs
        ],
    )
    # Each table under its own words, as the amendments are (v143: the input groups had none).
    return [*models, "", INPUTS_LABEL, "", *inputs]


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
        f"Locked on {_stamp(lock.frozen_at)} by {lock.frozen_by} (plan version "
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
        # A deviation the record gives no rerun check for has nothing to say in that column; a
        # column empty in every row is left out (v143: an empty "Verdicts unchanged" cell).
        checked = any(d.check for d in deviations)
        out += _table(
            ["Deviation", "Planned", "Ran", "Found", "Remediation"]
            + (["Verdicts unchanged"] if checked else []),
            [
                [d.deviation_id, d.planned, d.ran, d.found, d.remediation]
                + (
                    [
                        ("yes" if d.check.verdicts_unchanged else "no")
                        if d.check
                        else "no rerun check"
                    ]
                    if checked
                    else []
                )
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
    amendments = sorted(pkg.protocol.amendments, key=lambda a: a.to_version)
    out.append("")
    if amendments:
        out += [
            AMENDMENTS_LABEL,
            "",
            *_table(
                ["Amendment", "Version", "Made on", "Outcomes seen", "Why", "What it changed"],
                [
                    [
                        a.amendment_id,
                        f"{a.from_version} to {a.to_version}",
                        _stamp(a.at),
                        "yes" if a.outcome_accessed else "no",
                        a.reason,
                        a.impact + _taken_back(a, amendments),
                    ]
                    for a in amendments
                ],
            ),
        ]
    else:
        out.append("The plan was not amended after the lock.")
    added = pkg.results.added_analyses
    out.append("")
    if added:
        out += ["Analyses added after the lock:", ""]
        out += _table(
            ["Analysis", "Added at", "Why", "Estimand", "Method"],
            [[a.analysis_id, _stamp(a.added_at), a.reason, a.estimand, a.method] for a in added],
        )
    else:
        out.append("No analysis was added after the lock.")
    return out


def _taken_back(a, amendments) -> str:
    """What a later amendment took back of this one, said where this one's changes are listed."""
    later = [
        (b.amendment_id, u["what"])
        for b in amendments
        for u in (b.model_extra or {}).get("undoes") or []
        if u.get("amendment_id") == a.amendment_id
    ]
    return "".join(f" {b} took back {what}." for b, what in later)


def _stamp(at) -> str:
    """A moment as a reader reads it: "27 October 2026, 10:50 UTC"."""
    return f"{at.day} {at:%B %Y}, {at:%H:%M} UTC"


def _plan_rows(pkg: ExperimentResultPackage) -> list[list[object]]:
    """The plan by its digest: as it was locked, and as it stands when it was amended after the
    lock. One row with the record's current version alone reads as another plan than the one
    the Methods say was locked."""
    spec, lock = pkg.protocol.specification, pkg.protocol.lock
    if lock is None or str(lock.ees_version) == str(spec.version):
        return [["Plan", spec.ees_id, f"version {spec.version}", spec.sha256]]
    return [
        [PLAN_LOCKED, spec.ees_id, f"version {lock.ees_version}", lock.ees_sha256],
        [
            PLAN_NOW,
            spec.ees_id,
            f"version {spec.version}, after {len(pkg.protocol.amendments)} amendments "
            "(Supplementary Table S5)",
            spec.sha256,
        ],
    ]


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
        *_plan_rows(pkg),
        ["Job matrix", pkg.design.matrix_id, pkg.design.generation_mode, pkg.design.sha256],
    ]
    # How the record counts and rounds, in its own words: what a reader repeating a value needs
    # (how many students 20% of a test set is), which the text leaves here (an outside review of
    # v142 asked how 146 of 726 was counted).
    notes = [n.strip() for n in getattr(pkg.conventions, "notes", []) or [] if n.strip()]
    return _table(["Kind", "Id", "What", "SHA-256"], rows) + (
        ["", "The record's conventions, in its words:", ""] + [f"- {n}." for n in notes]
        if notes
        else []
    )


BUILDERS: dict[str, Callable[[ExperimentResultPackage], list[str]]] = {
    "S1": s1,
    "S2": s2,
    "S3": s3,
    "S4": s4,
    "S5": s5,
    "S6": s6,
}


#: The comparison with prior studies, as its heading names it.
PRIOR_TITLE = "Prior studies compared with this study"


def _listed(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " or " + items[-1]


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


#: The columns of the prior studies at a glance.
SUMMARY_COLUMNS = ["Study", "Population", "Validation", "Measure", "Reported", "Interval"]
#: The table that sets the prior studies at a glance beside this one.
SUMMARY_TITLE = "Prior studies at a glance"


#: Which column of the prior studies at a glance says, in the review's words, what a column of
#: the comparison quotes from the abstract.
SUMMARY_FOR = {"Metric": "Measure", "Split": "Validation", "Population": "Population"}


def quoted_from_summary(prior: list[list[str]], summary: list[list[str]]) -> list[list[str]]:
    """The comparison's rows with each "n/r" filled where the review's words for that column
    stand word for word in what the row already quotes from the study's abstract: the quote is
    then the abstract's own words for it (an outside review of v144: Feng's metric given as n/r
    beside a quoted result that reads "ROC-AUC values were 0.836 …", Praptomo's split beside
    "a stratified 80:20 hold-out design")."""
    by_study = {row[0]: row for row in summary[:-1]} if summary else {}
    out = []
    for row in prior:
        said = by_study.get(row[0])
        if said is None:
            out.append(row)
            continue
        quoted = " ".join(c for c in row[1:] if c != "n/r")
        new = list(row)
        for column, source in SUMMARY_FOR.items():
            j, k = PRIOR_COLUMNS.index(column), SUMMARY_COLUMNS.index(source)
            if new[j] != "n/r" or k >= len(said):
                continue
            words = re.sub(r"\s*\([^)]*\)\s*$", "", said[k]).strip()
            if not words or words == "n/r":
                continue
            m = re.search(re.escape(words), quoted, re.I)
            if m:
                new[j] = f"“{m[0]}”"
        out.append(new)
    return out


def supplementary(
    evidence: Evidence,
    prior: list[list[str]] | None = None,
    aside: list[dict] = (),
    summary: list[list[str]] | None = None,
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
            f"## {ASIDE_TABLE}: {ASIDE_TITLE}",
            "",
            "Each was weighed against every claim of the paper before its text was written, and "
            "the weighing was then checked a second time against the study's record, both with "
            "the AI assistance the paper discloses. The Limitations discuss the others.",
            "",
            *aside_table(evidence, list(aside)),
            "",
        ]
    if summary and len(summary) > 1:
        # The short table comes first: a reader sees what each study measured and reported,
        # and whether it gave an interval; the next table gives each in its abstract's words.
        n += 1
        none_gave = all(row[-1] == "none reported" for row in summary[:-1])
        lines += [
            f"## Supplementary Table S{n}: {SUMMARY_TITLE}",
            "",
            "One row for each prior study whose reported result the literature review recorded, in "
            "the review's words, with this study last; n/r: not stated in the study's abstract. "
            f"Supplementary Table S{n + 1} gives each study in the words of its own abstract."
            + (
                # what the review read of each study is its abstract: absent there is all it shows
                " None of the prior studies gives an interval in its abstract for what it reports."
                if none_gave
                else ""
            ),
            "",
            *_table(SUMMARY_COLUMNS, summary),
            "",
        ]
    if prior and len(prior) > 1:
        prior = quoted_from_summary(prior, summary or [])
        n += 1
        cell = lambda x: x.replace("|", "/")  # noqa: E731
        # A column no prior study's abstract states holds "n/r" in every row but this study's:
        # it is left out and named under the heading, so the table sets like beside like.
        empty = [
            j for j in range(1, len(PRIOR_COLUMNS)) if all(row[j] == "n/r" for row in prior[:-1])
        ]
        kept = [j for j in range(len(PRIOR_COLUMNS)) if j not in empty]
        # The column is empty, not the abstract: a result quoted word for word may name its
        # metric ("Prediction accuracy … is 79%"), so the note says which columns are left out
        # (v143: "None of these abstracts states the metric" above Berens et al.'s accuracy).
        unstated = (
            " The "
            + _listed([PRIOR_COLUMNS[j].lower() for j in empty]).replace(" or ", " and ")
            + f" column{'s are' if len(empty) > 1 else ' is'} left out: no abstract states "
            + ("them" if len(empty) > 1 else "it")
            + " apart from its result, which may name it; this study's are given in its Data "
            "and Methods."
            if empty
            else ""
        )
        lines += [
            f"## Supplementary Table S{n}: {PRIOR_TITLE}",
            "",
            "The studies for which the literature review recorded a reported result before this "
            "study was run. Text in quotation marks is from the study's own abstract, word for "
            "word; n/r: not stated there. Other studies the text cites are in the references."
            + unstated,
            "",
            "| " + " | ".join(PRIOR_COLUMNS[j] for j in kept) + " |",
            "| " + " | ".join("---" for _ in kept) + " |",
            *["| " + " | ".join(cell(row[j]) for j in kept) + " |" for row in prior],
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
        f"- Plan {spec.ees_id}, version {pkg.protocol.lock.ees_version}, locked "
        f"{pkg.protocol.lock.frozen_at:%d %B %Y}"
        + (
            f"; amended after the lock to version {spec.version}"
            if str(pkg.protocol.lock.ees_version) != str(spec.version)
            else ""
        ),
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
            f"; {len(splits)} splits of {splits[0].n_train} {part_words(splits[0])[0]} and "
            f"{splits[0].n_test} {part_words(splits[0])[1]} records"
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
