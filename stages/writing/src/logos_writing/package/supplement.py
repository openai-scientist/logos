"""The supplementary material, the model card and the datasheet: written by code from the
record, so a reviewer can check every run, group, grid, plan, deviation and environment the
paper rests on. A field the record does not hold stays a placeholder for the authors.

The model card follows the sections of Mitchell et al., "Model Cards for Model Reporting"
(FAT* 2019); the datasheet those of Gebru et al., "Datasheets for Datasets" (Communications of
the ACM, 2021).
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Callable, Mapping

from logos_contract.artifacts import ExperimentResultPackage
from logos_contract.artifacts.experiment_result import AS_DESCRIBED, AS_LOCKED

from logos_writing import studies as st
from logos_writing.evidence import (
    Evidence,
    fits_models,
    level_words,
    margins_of,
    part_words,
    places_for,
    role_said,
    shared_places,
)
from logos_writing.exhibits import _num as _shown
from logos_writing.figures import SHARE_OF
from logos_writing.limit_weighing import ASIDE_TABLE
from logos_writing.threat_reading import WOULD_TEST
from logos_writing.tokens import MINUS, render
from logos_writing.verbalize import (
    SUPPLEMENTARY,
    as_planned,
    recorded_use,
    supplementary_of,
    what_it_is,
)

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


def _num(x: float | None, unit: str = "", places: int = 4) -> str:
    """A value of the record as the tables print it: a count whole, any other to four places,
    a negative one with the sign the text prints. One that is not zero takes the places it needs
    not to print as zero ("−0.0000" for a difference of −0.000039)."""
    if x is None:
        return ""
    if unit == "count" and float(x).is_integer():
        said = f"{x:,.0f}"
    else:
        said = f"{x:.{places_for([x], places)}f}"
    return said.replace("-", MINUS)


def _metric(pkg: ExperimentResultPackage, metric_id: str | None) -> str:
    """A metric by its name, never by the record's code for it ("Brier score", not "brier")."""
    metrics = pkg.protocol.specification.metrics
    return next((m.name for m in metrics if m.metric_id == metric_id), metric_id or "")


def _words(value: str) -> str:
    """A role or a kind the record gives as an identifier, in words: "project manager"."""
    text = str(value or "").strip()
    return text.replace("_", " ") if re.fullmatch(r"[a-z]+(?:_[a-z]+)*", text) else text


#: From this length, a text that several cells of a table share is said once under it.
NOTED = 60


def _noted(rows: list[list[object]]) -> tuple[list[list[object]], list[str]]:
    """The rows with each long text several cells share given once, as a note under the table
    that the cells point to: the plan of COIL run c8ae194c, one rule of multiplicity in seven
    rows, took ten turned pages, most of them empty."""
    held = Counter(c for r in rows for c in r if isinstance(c, str) and len(c) > NOTED)
    marks = {c: chr(ord("a") + i) for i, c in enumerate(c for c, n in held.items() if n > 1)}
    out = [
        [f"note {marks[c]}" if isinstance(c, str) and c in marks else c for c in r] for r in rows
    ]
    return out, [f"- Note {mark}: {text.rstrip('.')}." for text, mark in marks.items()]


def s1(pkg: ExperimentResultPackage) -> list[str]:
    jobs = {j.job_id: j for j in pkg.design.jobs}
    runs = {r.run_id: r for r in pkg.execution.runs}
    rows = []
    for o in pkg.results.observations:
        run = runs.get(o.run_id)
        job = jobs.get(run.job_id) if run else None
        rows.append(
            [
                *([st.name_of(pkg, st.study_of(o) or "")] if st.several(pkg) else []),
                o.run_id,
                job.treatment_id if job else "",
                job.seed if job else "",
                job.split_id if job else "",
                _metric(pkg, o.metric_id),
                _num(o.value),
                o.status,
            ]
        )
    observed = {o.run_id for o in pkg.results.observations}
    left = [r for r in pkg.execution.runs if r.status == "completed" and r.run_id not in observed]
    note = [
        "",
        f"The {len(observed):,} runs above are those the record gives a value of their own; the "
        f"other {len(left):,} enter the paper through the analyses taken over them.",
    ]
    header = ["Run", "Treatment", "Seed", "Split", "Metric", "Value", "Status"]
    return _table([*(["Study"] if st.several(pkg) else []), *header], rows) + (
        note if left and observed else []
    )


#: The words over each part of Supplementary Table S2 in a paper on several studies.
BESIDE_LABEL = "The comparisons that decide no hypothesis, each on the rows its study read:"
BY_GROUP_LABEL = "The results by group:"


def _beside(pkg: ExperimentResultPackage) -> list[str]:
    """The comparisons a paper on several studies leaves out of its main table: those of the
    development rows, the other pairs of models, the secondary analyses and every robustness
    check, each with what it repeats and how."""
    analyses = {a.analysis_id: a for a in pkg.analyses()}
    decided = {c.comparison_id for c in st.deciding(pkg)}
    places = shared_places(pkg.results.comparisons, margins_of(pkg))

    def kind(c) -> str:
        a = analyses.get(c.analysis_id)
        if c.role == "robustness":
            return f"check of {c.analysis_id}: {c.method}" if c.method else "robustness check"
        if a is not None and a.secondary:
            return "secondary, planned"
        return "exploratory" if a is None or a.analysis_class == "exploratory" else c.role

    def over(c) -> str:
        a = analyses.get(c.analysis_id)
        return (a.unit_of_analysis or "").split(",")[0].strip() if a is not None else ""

    rows = [
        [
            s.name,
            c.comparison_id,
            f"{c.target_treatment_id} − {c.control_treatment_id}",
            _metric(pkg, c.metric_id),
            _shown(c.estimate, places[c.comparison_id], signed=True)
            + (
                f" [{_shown(c.ci_low, places[c.comparison_id])}, "
                f"{_shown(c.ci_high, places[c.comparison_id])}]"
                if c.ci_low is not None
                else ""
            ),
            over(c),
            kind(c),
        ]
        for s in pkg.studies
        for c in st.of_study(pkg.results.comparisons, s.study_id)
        if c.comparison_id not in decided
    ]
    if not rows:
        return []
    header = ["Study", "Id", "Comparison", "Metric", f"Estimate [{_interval(pkg)}]", "Taken over",
              "What it is"]  # fmt: skip
    return [BESIDE_LABEL, "", *_table(header, rows), ""]


def s2(pkg: ExperimentResultPackage) -> list[str]:
    """Each result by group with the count it is taken over, named as the record's unit names
    it ("share of dropouts": the dropouts of the group, never its rows), so the count is not read
    as the size of the group."""
    exploratory = {
        a.analysis_id
        for a in pkg.analyses()
        if a.analysis_class == "exploratory" and not a.secondary
    }

    def taken_over(d) -> str:
        counted = d.unit.removeprefix(SHARE_OF) if d.unit.startswith(SHARE_OF) else ""
        return f"{d.n:,} {counted}".strip()

    def value(d) -> str:
        extra = d.model_extra or {}
        if extra.get("ci_low") is None or extra.get("ci_high") is None:
            return _num(d.value, d.unit)
        # an estimate and its interval share their places
        shared = [d.value, extra["ci_low"], extra["ci_high"]]
        at, low, high = (_num(x, places=places_for(shared, 4)) for x in shared)
        return f"{at} [{low}, {high}]"

    def of(d) -> list[str]:
        """The study in a column of its own, and the label without it: a name put inside a label
        parted its words ("fold 0 in German Credit (number 1 of 5)")."""
        if not st.several(pkg):
            return [d.label]
        name = st.name_of(pkg, st.study_of(d) or "")
        head, found, rest = d.label.rpartition(f" in {name}")
        return [name, head + rest if name and found else d.label]

    beside = _beside(pkg) if st.several(pkg) else []
    rows = [
        [
            *of(d),
            _metric(pkg, d.metric_id),
            value(d),
            taken_over(d),
            ("small group; " if d.n < SMALL_GROUP else "")
            + ("exploratory" if d.analysis_id in exploratory else "planned"),
        ]
        for d in pkg.results.descriptives
        if d.analysis_id and d.n is not None
    ]
    if not rows:
        return [*beside, "The record holds no results by group."]
    beside += [BY_GROUP_LABEL, ""] if beside else []
    shown = (
        f"Value [{_interval(pkg)}]"
        if any((d.model_extra or {}).get("ci_low") is not None for d in pkg.results.descriptives)
        else "Value"
    )
    header = [*(["Study"] if st.several(pkg) else []), "Group", "Metric", shown]
    return [*beside, *_table([*header, "Taken over", "Note"], rows)] + [
        "",
        "Taken over: the cases each value is a share or a mean of. A value taken over fewer than "
        f"{SMALL_GROUP} is marked small: it moves much with a few cases.",
    ]


def _grid(grid: dict) -> str:
    return "; ".join(f"{k} ∈ {{{', '.join(map(str, v))}}}" for k, v in grid.items()) or "fixed"


def _searched(chosen: dict) -> str:
    """What a study's search chose for one model: the settings of the model scored on the sealed
    rows, then how often each setting won over the development folds."""
    sealed = "; ".join(f"{k} = {v}" for k, v in (chosen.get("sealed") or {}).items())
    counts = (chosen.get("development") or {}).get("counts") or {}
    folds = "; ".join(
        f"{k} = " + ", ".join(f"{v} ({n})" for v, n in sorted(c.items(), key=lambda x: -x[1]))
        for k, c in counts.items()
    )
    parts = [f"sealed rows: {sealed}" if sealed else "", f"folds: {folds}" if folds else ""]
    return ". ".join(x for x in parts if x) or "not recorded"


def _models_by_study(pkg: ExperimentResultPackage) -> list[str]:
    """Each study's models with the grid it searched and what the search chose."""
    spec = pkg.protocol.specification
    rows = []
    for s in pkg.studies:
        tuned = s.tuned
        for t in spec.treatments:
            if t.treatment_id not in s.treatment_ids:
                continue
            held = tuned.get(t.treatment_id) or {}
            rows.append(
                [
                    s.name,
                    t.treatment_id,
                    role_said(t),
                    what_it_is(t, spec.treatments),
                    _grid(held.get("grid") or {}),
                    _searched(held.get("chosen") or {}) if held.get("grid") else "",
                ]
            )
    return _table(["Study", "Treatment", "Role", "Model", "Grid", "Chosen"], rows)


def s3(pkg: ExperimentResultPackage) -> list[str]:
    spec = pkg.protocol.specification
    models = (
        _models_by_study(pkg)
        if st.several(pkg)
        else _table(
            ["Treatment", "Role", "Model", "Inputs", "Grid"]
            if fits_models(spec) or not spec.treatments
            else ["Group", "Role", "Rows"],
            [
                [
                    t.treatment_id,
                    role_said(t),
                    what_it_is(t, spec.treatments),
                    *([", ".join(t.inputs), _grid(t.grid)] if fits_models(spec) else []),
                ]
                for t in spec.treatments
            ],
        )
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
    if not spec.inputs and not fits_models(spec):
        return models
    # Each table under its own words, as the amendments are (v143: the input groups had none).
    return [*models, "", INPUTS_LABEL, "", *inputs]


def s4(pkg: ExperimentResultPackage) -> list[str]:
    lock = pkg.protocol.lock
    rows = [
        [
            a.analysis_id,
            "secondary" if a.secondary else a.analysis_class,
            ", ".join(a.hypothesis_ids),
            a.estimand,
            a.comparison,
            a.method,
            a.interval or "",
            a.unit_of_analysis,
            a.multiplicity or "",
            _decision(a.decision) if a.decision else "",
        ]
        for a in pkg.protocol.specification.analyses
    ]
    rows, notes = _noted(rows)
    by = _words(lock.frozen_by)

    def joined(*parts: object) -> str:
        """The parts of one cell that hold something, each ended once."""
        return "; ".join(x.rstrip(".;") for p in parts if (x := str(p).strip()))

    return [
        *(
            _plans(pkg)
            if st.several(pkg)
            else [
                f"Locked{f' on {_stamp(lock.frozen_at)}' if lock.dated else ''} by "
                f"{'the ' if by != lock.frozen_by else ''}{by} "
                f"(plan version {lock.ees_version})."
            ]
        ),
        "",
        # Ten columns took a turned page for every two rows, most of it empty: what each analysis
        # is, what it estimates, how it compares and how it is read stand each in one cell.
        *_table(
            ["Analysis", "Class", "Estimand", "Comparison and method", "Reading"],
            [
                [
                    aid,
                    joined(kind, hypotheses),
                    estimand,
                    joined(
                        # a description compares nothing, and its class says what it is
                        "" if comparison.startswith("None") else comparison,
                        method,
                        unit and f"unit of analysis: {unit}",
                    ),
                    joined(
                        interval,
                        multiplicity and f"multiplicity: {multiplicity}",
                        decides and f"decided when {decides}",
                    )
                    or "decides no hypothesis",
                ]
                for (
                    aid,
                    kind,
                    hypotheses,
                    estimand,
                    comparison,
                    method,
                    interval,
                    unit,
                    multiplicity,
                    decides,
                ) in rows
            ],
        ),
        *(["", *notes] if notes else []),
    ]


def _plans(pkg: ExperimentResultPackage) -> list[str]:
    """Each study's plan apart from its analyses: when it was locked and first run, its question,
    its hypotheses in its own words and what was known of its data before the lock."""
    said = {h.hypothesis_id: h.statement for h in pkg.protocol.specification.hypotheses}
    out = []
    for s in pkg.studies:
        by = _words(s.lock.frozen_by) if s.lock else ""
        when = (
            f"locked on {_stamp(s.lock.frozen_at)} by "
            f"{'the ' if by != s.lock.frozen_by else ''}{by} (plan version {s.lock.ees_version})"
            if s.lock
            else "never locked"
        )
        out += [f"{s.name}: {when}; first run on {_stamp(s.started_at)}.", ""]
        out.append(f"- Question: {s.question}")
        out += [f"- {h}: {as_planned(said[h].strip())}" for h in s.hypothesis_ids if h in said]
        out += [
            f"- Margin of {', '.join(a.hypothesis_ids)} ({a.decision.min_effect:g}): "
            + a.sesoi_source
            for a in st.of_study(pkg.protocol.specification.analyses, s.study_id)
            if a.analysis_class == "confirmatory"
            and a.sesoi_source
            and a.decision
            and a.decision.min_effect
        ]
        out += [f"- Known before the lock: {x}" for x in s.prior_knowledge]
        out.append("")
    return [*out, "The analyses of the plans:"]


def plans_held(plans: Mapping[str, bytes]) -> list[str]:
    """The files of the plans in the submission package, each with its digest: the table words
    the plans for reading, and a reader who holds it to them needs the files the locks fixed (an
    outside review of the joint paper: a title said "as it was locked" over reworded text)."""
    return [
        "",
        "This table restates the plan for reading. The submission package holds each plan "
        "file unchanged since its lock:",
        "",
        *_table(
            ["Plan file", "SHA-256"],
            [
                [name, hashlib.sha256(body).hexdigest()]
                for name, body in plans.items()
                if name.endswith(".json")
            ],
        ),
    ]


def _interval(pkg) -> str:
    """How a column's head names its intervals: by their level where all share one."""
    levels = {c.ci_level for c in pkg.results.comparisons if c.ci_level}
    return "interval" if len(levels) > 1 else f"{level_words(*levels or {0.95})} interval"


def _decision(rule) -> str:
    """The side and the size a result must show for its claim. A claim of equivalence is read
    within its margin, never as a gain past it (COIL run c8ae194c: "less than 0.0, by at least
    0.005" beside a hypothesis of equivalence)."""
    if (rule.model_extra or {}).get("claim") == "equivalence" and rule.min_effect:
        return f"within ±{rule.min_effect:g} of {rule.null_value:g}"
    if (rule.model_extra or {}).get("claim") == "below" and rule.min_effect:
        up = rule.direction == "greater"
        return f"less than {rule.min_effect:g}" if up else f"greater than {-rule.min_effect:g}"
    size = f", by at least {rule.min_effect:g}" if rule.min_effect else ""
    return f"{rule.direction} than {rule.null_value:g}{size}"


def s5(pkg: ExperimentResultPackage) -> list[str]:
    out: list[str] = []
    deviations = pkg.protocol.deviations
    if deviations:
        # A deviation the record gives no rerun check for has nothing to say in that column; a
        # column empty in every row is left out (v143: an empty "Verdicts unchanged" cell).
        checked = any(d.check for d in deviations)
        # "as locked" and "as described" are the record's marks for a plan it does not quote
        planned = [("" if d.planned == AS_LOCKED else d.planned) for d in deviations]
        ran = [("" if d.ran == AS_DESCRIBED else d.ran) for d in deviations]
        told = [(name, cells) for name, cells in (("Planned", planned), ("Ran", ran)) if any(cells)]
        # what each was, beside why and what was done: the Methods tell it in one sentence and
        # analyses withdrawn after they ran only here (an outside review of I16)
        out += _table(
            ["Deviation", "What", *(name for name, _ in told), "Found", "Why, and what was done"]
            + (["Verdicts unchanged"] if checked else []),
            [
                [
                    d.deviation_id,
                    d.description,
                    *(cells[n] for _, cells in told),
                    d.found,
                    d.remediation,
                ]
                + (
                    [
                        ("yes" if d.check.verdicts_unchanged else "no")
                        if d.check
                        else "no rerun check"
                    ]
                    if checked
                    else []
                )
                for n, d in enumerate(deviations)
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
    elif deviations:
        # a plan locked a second time is told as a deviation, so "not amended" would deny it
        out.append("The record holds no other change to a plan after its lock.")
    else:
        out.append("The plan was not amended after the lock.")
    added = pkg.results.added_analyses
    out.append("")
    if added:
        out += ["Analyses added after the lock:", ""]
        # what an analysis estimates is said once where the record gives its reason in its words
        own = [a.estimand.rstrip(".") != a.reason.rstrip(".") for a in added]
        out += _table(
            ["Analysis", "Added at", "Why", *(["Estimand"] if any(own) else []), "Method"],
            [
                [
                    a.analysis_id,
                    _stamp(a.added_at),
                    a.reason,
                    *([a.estimand if said else "as in Why"] if any(own) else []),
                    a.method,
                ]
                for a, said in zip(added, own, strict=True)
            ],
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


def _short(record_id: str) -> str:
    """An id of the platform's own as a reader can hold it: the first part of a machine's."""
    machine = re.fullmatch(r"([0-9a-f]{8})-[0-9a-f]{4}-[0-9a-f-]{22,}", str(record_id))
    return machine[1] if machine else str(record_id)


def _known(value: str | None) -> str:
    """What the record holds of a machine; nothing when it says it does not know."""
    text = str(value or "").strip()
    return "" if text.lower() in ("", "unknown", "not stated", "none") else text


def _plan_rows(pkg: ExperimentResultPackage) -> list[list[object]]:
    """The plan by its digest: as it was locked, and as it stands when it was amended after the
    lock. One row with the record's current version alone reads as another plan than the one
    the Methods say was locked."""
    spec, lock = pkg.protocol.specification, pkg.protocol.lock
    if st.several(pkg):
        # the paper has no plan of its own: each study's, by the digest its lock fixed
        return [
            [f"Plan, {s.name}", s.study_id, f"version {s.lock.ees_version}", s.lock.ees_sha256]
            for s in pkg.studies
            if s.lock
        ]
    if lock is None or str(lock.ees_version) == str(spec.version):
        return [["Plan", _short(spec.ees_id), f"version {spec.version}", spec.sha256]]
    return [
        [PLAN_LOCKED, _short(spec.ees_id), f"version {lock.ees_version}", lock.ees_sha256],
        [
            PLAN_NOW,
            _short(spec.ees_id),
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
                "; ".join(
                    x
                    for x in (
                        e.runtime,
                        f"{e.packages} packages",
                        _known(e.hardware) or "hardware not recorded",
                        _known(e.os) or "operating system not recorded",
                    )
                    if x
                ),
                e.lockfile_sha256,
            ]
            for e in p.environments
        ],
        *[["Data", d.data_id, f"{d.name}, {d.version}", d.sha256] for d in p.data],
        *[["Code", c.code_id, c.command, c.sha256] for c in p.code],
        *_plan_rows(pkg),
        *(
            [
                [f"Research package, {s.name}", s.study_id, "as approved", s.package_sha256]
                for s in pkg.studies
                if s.package_sha256
            ]
            if st.several(pkg)
            else [
                [
                    "Planned runs",
                    pkg.design.matrix_id,
                    f"{_words(pkg.design.generation_mode)} set, {len(pkg.design.jobs):,} runs",
                    pkg.design.sha256,
                ]
            ]
        ),
    ]
    # How the record counts and rounds, in its own words: what a reader repeating a value needs
    # (how many students 20% of a test set is), which the text leaves here (an outside review of
    # v142 asked how 146 of 726 was counted).
    notes = [n.strip() for n in getattr(pkg.conventions, "notes", []) or [] if n.strip()]
    return _table(["Kind", "Id", "What", "SHA-256"], rows) + (
        ["", "The record's conventions, in its words:", ""] + [f"- {n.rstrip('.')}." for n in notes]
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
        # What would test it has a column of its own.
        text = (text or "").split(WOULD_TEST, 1)[0].strip()
        try:
            return render(text, evidence.ledger, labels, lambda keys: "; ".join(keys))
        except KeyError:
            return text

    return _table(
        ["Limitation", "Why no claim changes", "Direction if it holds", "What would resolve it"],
        [
            [
                said(e.get("text", "")) or e["statement_id"],
                # The weighing names values by their marks as the statement does: three rows of
                # the first paper on three studies printed "{{E5b-7}}" as it stands.
                *(said(e["weight"].get(k)) for k in ("why", "direction", "remedy")),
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


def _stated(names: list[str], rows: list[list[str]], beside: str = "") -> tuple[list[int], str]:
    """The columns of a table that sets the prior studies above this one, and the sentence that
    names those left out: a column that holds "n/r" in every prior study's row sets nothing
    beside this study's (COIL: population and validation, "n/r" eight times each). ``beside``:
    where the reader may still find what such a column would hold."""
    empty = [j for j in range(1, len(names)) if all(row[j] == "n/r" for row in rows[:-1])]
    kept = [j for j in range(len(names)) if j not in empty]
    if not empty:
        return kept, ""
    return kept, (
        " The "
        + _listed([names[j].lower() for j in empty]).replace(" or ", " and ")
        + f" column{'s are' if len(empty) > 1 else ' is'} left out: the review recorded none"
        + f"{beside}; this study's are given in its Data and Methods."
    )


def supplementary(
    evidence: Evidence,
    prior: list[list[str]] | None = None,
    aside: list[dict] = (),
    summary: list[list[str]] | None = None,
    plans: Mapping[str, bytes] | None = None,
) -> str:
    """``prior``: the prior studies set beside this one, from the literature cards (none when
    no card reached the run); ``aside``: the limitations weighed at the lock as changing no
    claim (``Frame.aside``), which the Limitations name by their table; ``plans``: the plan files
    the submission package holds, by their place in it."""
    pkg = evidence.pkg
    lines = ["# Supplementary material", ""]
    for key, what in supplementary_of(pkg).items():
        lines += [
            f"## Supplementary Table {key}: {what[:1].upper()}{what[1:]}",
            "",
            *BUILDERS[key](pkg),
            *(plans_held(plans) if key == "S4" and plans else []),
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
        kept, unstated = _stated(SUMMARY_COLUMNS, summary)
        lines += [
            f"## Supplementary Table S{n}: {SUMMARY_TITLE}",
            "",
            "One row for each prior study whose reported result the literature review recorded, in "
            "the review's words, with this study last; n/r: the review recorded none. "
            f"Supplementary Table S{n + 1} gives each study in the words of its own abstract."
            + (
                # what the review read of each study is its abstract: absent there is all it shows
                " None of the prior studies gives an interval in its abstract for what it reports."
                if none_gave
                else ""
            )
            + unstated,
            "",
            *_table(
                [SUMMARY_COLUMNS[j] for j in kept], [[row[j] for j in kept] for row in summary]
            ),
            "",
        ]
    if prior and len(prior) > 1:
        prior = quoted_from_summary(prior, summary or [])
        n += 1
        cell = lambda x: x.replace("|", "/")  # noqa: E731
        # The column is empty, not the abstract: a result quoted word for word may name its
        # metric ("Prediction accuracy … is 79%"), so the note says which columns are left out
        # (v143: "None of these abstracts states the metric" above Berens et al.'s accuracy).
        kept, unstated = _stated(
            PRIOR_COLUMNS, prior, " apart from the quoted text, which may name it"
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


def _plan_line(pkg: ExperimentResultPackage) -> str:
    spec, lock = pkg.protocol.specification, pkg.protocol.lock
    return (
        f"- Plan {_short(spec.ees_id)}, version {lock.ees_version}, locked"
        + (f" {lock.frozen_at:%d %B %Y}" if lock.dated else " (the record holds no date)")
        + (
            f"; amended after the lock to version {spec.version}"
            if str(lock.ees_version) != str(spec.version)
            else ""
        )
    )


def _read_and_tuned(pkg: ExperimentResultPackage, t) -> str:
    """What a model reads and the grid it was tuned over, as the model card says it: study by
    study when several had it."""

    def said(grid) -> str:
        return "; ".join(f"{k} ∈ {{{', '.join(map(str, v))}}}" for k, v in grid.items()) or "none"

    if not st.several(pkg):
        return f"on input groups {', '.join(t.inputs)}; grid {said(t.grid)}"
    had = [s for s in pkg.studies if t.treatment_id in s.treatment_ids]
    alike = st.alike(pkg, lambda s: st.grid_of(pkg, t.treatment_id, s.study_id))
    held = [(grid, [s for s in who if s in had]) for grid, who in alike]
    grids = [f"grid in {st.named(who)}: {said(grid)}" for grid, who in held if who]
    return f"on the inputs of each study that had it, {st.named(had)}; {'; '.join(grids)}"


def model_card(evidence: Evidence, intended: list[str], limits: list[str]) -> str:
    """``intended``: the statements of the model's intended use; ``limits``: of its limits."""
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    proposed = [t for t in spec.treatments if t.role == "proposed"]
    metrics = [m for m in spec.metrics]
    splits = pkg.design.randomization.splits
    main = (
        st.deciding(pkg)
        if st.several(pkg)
        else [c for c in pkg.results.comparisons if c.role == "primary"]
    )
    places = shared_places(pkg.results.comparisons, margins_of(pkg))  # as the paper prints them
    served = recorded_use(spec)
    lines = [
        "# Model card",
        "",
        "## Model details",
        "",
        *[
            f"- {t.treatment_id}: {what_it_is(t, spec.treatments)} {_read_and_tuned(pkg, t)}"
            for t in proposed
        ],
        f"- Developed by: {TO_COMPLETE.format('the authors and their institution')}",
        *(
            [
                f"- Plan of {s.name}: version {s.lock.ees_version}, locked "
                f"{s.lock.frozen_at:%d %B %Y}"
                for s in pkg.studies
                if s.lock
            ]
            if st.several(pkg)
            else [_plan_line(pkg)]
        ),
        "",
        "## Intended use",
        "",
        f"- Purpose: {served.get('use') or spec.objective}",
        *([f"- Users: {served['users']}"] if served.get("users") else []),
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
            f"; {len(splits)} split{'s' if len(splits) > 1 else ''} of "
            f"{splits[0].n_train:,} {part_words(splits[0])[0]} and "
            f"{splits[0].n_test:,} {part_words(splits[0])[1]} records"
            if splits and not st.several(pkg)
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
            f"- {c.comparison_id} ({c.label}, {_metric(pkg, c.metric_id)}): "
            f"{_shown(c.estimate, places[c.comparison_id], signed=True)}"
            + (
                f" [{_shown(c.ci_low, places[c.comparison_id])}, "
                f"{_shown(c.ci_high, places[c.comparison_id])}]"
                if c.ci_low is not None
                else ""
            )
            for c in main
        ],
        "- By run: Supplementary Table S1; by group: Supplementary Table S2.",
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


#: Where the platform keeps a file of its own, by its machine id.
PLATFORM_URI = re.compile(r"^[a-z][a-z-]*:[0-9a-f]{8}-[0-9a-f]{4}-", re.I)


def _fact(value: object) -> str:
    """A count or a share of the record as a reader reads it: "9,822", "0.0597"."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    return f"{value:,}" if isinstance(value, int) else _num(value)


def datasheet(evidence: Evidence) -> str:
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    lines = ["# Datasheet", ""]
    for d in pkg.provenance.data:
        study = next((s for s in pkg.studies if s.data_id == d.data_id), None)
        classes = ", ".join(f"{k}: {v:,}" for k, v in d.classes.items())
        facts = ", ".join(f"{k.replace('_', ' ')}: {_fact(v)}" for k, v in d.facts.items())
        # an address of the platform's own ("dataset-version:0d7332d7-…") leads a reader nowhere
        at = "" if PLATFORM_URI.match(str(d.uri or "")) else f"file {d.uri}; "
        lines += [
            f"## {d.name}",
            "",
            "### Motivation",
            "",
            f"- Used here for: {recorded_use(spec).get('use') or spec.objective}",
            f"- Created by and for: {TO_COMPLETE.format('who created the data set and why')}",
            "",
            "### Composition",
            "",
            f"- {d.rows:,} rows and {d.columns:,} columns"
            + (f"; classes before exclusions: {classes}" if classes else ""),
            f"- After the exclusion rule: {facts}",
            f"- Personal data: {'yes' if d.personal_data else 'no'}",
            "",
            "### Collection process",
            "",
            f"- {TO_COMPLETE.format('how and when the records were collected')}",
            "",
            "### Preprocessing, cleaning and labelling",
            "",
            f"- Exclusion rule: {study.exclusion_rule if study else spec.exclusion_rule}",
            "",
            "### Uses",
            "",
            f"- This study: {study.question if study else spec.question}",
            "",
            "### Distribution",
            "",
            f"- {d.version}; licence: {d.license or TO_COMPLETE.format('the licence')}; cited as "
            f"{d.citation or TO_COMPLETE.format('the reference of the data')}; {at}SHA-256 "
            f"{d.sha256}",
            "",
            "### Maintenance",
            "",
            f"- {TO_COMPLETE.format('who maintains the data set and how errors are reported')}",
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"
