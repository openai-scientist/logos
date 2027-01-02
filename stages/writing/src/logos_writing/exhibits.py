"""The tables and figures of the paper, built by code from the package: no model draws a chart or
fills a table cell.

``tab:main`` lists the comparisons (planned, robustness, sensitivity) with their intervals and the
verdicts; ``tab:models`` gives each treatment's mean over its runs, computed from the
observations. Each package figure is drawn from the data it carries.
"""

from __future__ import annotations

import io
import re
import textwrap
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

from logos_contract.artifacts.experiment_result import ExperimentResultPackage, FigureData

from logos_writing import figures as pf
from logos_writing.evidence import (
    Evidence,
    _joined,
    fits_models,
    level_words,
    margins_of,
    part_words,
    role_said,
    shared_places,
    verdict_cell,
)
from logos_writing.studies import several
from logos_writing.style import PROPER
from logos_writing.tokens import MINUS, places_for


@dataclass
class Table:
    key: str  # tab:<id>
    caption: str
    header: list[str]
    rows: list[list[str]]
    align: str  # one letter per column: l, r or c
    #: The ledger keys whose values the table shows: a sentence pointing at it prints one.
    keys: set[str] = field(default_factory=set)
    #: The rows a new part of the table starts at, each set apart by a line.
    parts: list[int] = field(default_factory=list)


def _num(value: float | None, places: int = 3, signed: bool = False) -> str:
    if value is None:
        return ""
    places = places_for([value], places)
    if round(value, places) == 0:
        value = 0.0  # never "−0.000": a value that rounds to zero has no sign
    text = f"{value:+.{places}f}" if signed else f"{value:.{places}f}"
    return text.replace("-", MINUS)


def p_cell(value: float | None) -> str:
    """A p as a table prints it: below 0.001 it is said so, never as 0.000000."""
    return "<0.001" if value is not None and value < 0.001 else _num(value)


#: The order the comparisons are read in: what decides the hypotheses, then what checks it, then
#: what decides nothing.
KIND_ORDER = ("planned", "component", "robustness", "secondary", "exploratory")


def in_reading_order(
    comparisons: list, rows: list[list[str]], analyses: list[str]
) -> tuple[list[list[str]], list[int]]:
    """The rows of the comparisons with those that decide a hypothesis first, their rechecks next
    and the exploratory ones last, each recheck after its analysis in the plan's order
    (``analyses``), with the row each kind starts at. In the record's order COIL's three planned
    comparisons stood third, sixth and ninth of 34 rows, and the rechecks of one analysis stood
    apart."""
    place = {a: i for i, a in enumerate(analyses)}
    ordered = sorted(
        zip(comparisons, rows, strict=True),
        key=lambda x: (KIND_ORDER.index(x[1][3]), place.get(x[0].analysis_id, len(place))),
    )
    kinds = [row[3] for _, row in ordered]
    return [row for _, row in ordered], [
        n for n in range(1, len(kinds)) if kinds[n] != kinds[n - 1]
    ]


def main_table(evidence: Evidence) -> Table | None:
    pkg = evidence.pkg
    comparisons = pkg.results.comparisons
    if not comparisons:
        return None
    analyses = {a.analysis_id: a for a in pkg.analyses()}
    verdict_of: dict[str, str] = {}
    for j in evidence.judgements:
        for cid in j.comparison_ids:
            verdict_of[cid] = verdict_cell(j.verdict)
    # a run that explored first says which round each result came from: every comparison here was
    # computed on the confirmation rows, the search's own estimates are in the methods
    searched = bool((pkg.model_extra or {}).get("research_tree"))
    rows = []
    # The table's level is the one most of its intervals have.
    levels = [c.ci_level for c in comparisons if c.ci_level]
    level = max(set(levels), key=levels.count) if levels else None
    # Comparisons in more than one metric (one hypothesis read in the Brier score, another in
    # ROC AUC) say their metric in their own row: a caption naming one metric would give the
    # others its direction (I08's second table was captioned "Comparisons in Brier score").
    named = {m.metric_id: m for m in pkg.protocol.specification.metrics}
    several = [named[k] for k in dict.fromkeys(c.metric_id for c in comparisons) if k in named]
    # the adjusted p-value of each comparison a hypothesis is decided by (``<id>-p``): a paper
    # that says its decisions follow adjusted p-values prints them (I05, C01 printed none)
    held = {d.descriptive_id: d for d in pkg.results.descriptives}
    p_of = {
        c.comparison_id: held[f"{c.comparison_id}-p"].value
        for c in comparisons
        if f"{c.comparison_id}-p" in held
    }
    # a study of one hypothesis adjusts nothing
    fixed = all((held[f"{cid}-p"].basis or "").startswith("adjusted") for cid in p_of)
    p_name = "Adjusted p" if fixed else "p"
    decimals = shared_places(pkg.results.comparisons, margins_of(pkg))
    for c in comparisons:
        a = analyses.get(c.analysis_id)
        hyp = ", ".join(a.hypothesis_ids) if a and a.hypothesis_ids else ""
        kind = (
            "secondary"
            if a and a.secondary
            else "exploratory"
            if a and a.analysis_class == "exploratory"
            else {"primary": "planned", "robustness": "robustness", "component": "component"}[
                c.role
            ]
        )
        # at the decimals the text prints the analysis and its rechecks at
        ends = decimals[c.comparison_id]
        interval = (
            f"[{_num(c.ci_low, ends)}, {_num(c.ci_high, ends)}]" if c.ci_low is not None else ""
        )
        if interval and c.ci_level and c.ci_level != level:
            # An interval at another level than the table's says so in its own cell.
            interval += f" ({level_words(c.ci_level)})"
        adjusted = p_of.get(c.comparison_id)
        rows.append(
            [
                c.comparison_id,
                # a recheck's id names its analysis ("A3-R1"): its cell says what changed
                c.label.removeprefix(f"{c.analysis_id}, ")
                + (
                    f" ({named[c.metric_id].name})"
                    if len(several) > 1 and c.metric_id in named
                    else ""
                ),
                hyp,
                kind,
                _num(c.estimate, ends, signed=True),
                interval,
                verdict_of.get(c.comparison_id, ""),
                *([p_cell(adjusted)] if p_of else []),
                *([f"confirmation, round {pkg.version}"] if searched else []),
            ]
        )
    # an empty Verdict cell reads as a result left out unless the caption says why
    undecided = bool(verdict_of) and any(c.comparison_id not in verdict_of for c in comparisons)
    rows, parts = in_reading_order(comparisons, rows, list(analyses))
    width = level_words(level) if level else ""
    metric = next(
        (m for m in pkg.protocol.specification.metrics if m.primary),
        pkg.protocol.specification.metrics[0],
    )
    return Table(
        "tab:main",
        (
            "Comparisons, each in the metric its row names. "
            if len(several) > 1
            else f"Comparisons in {_lowered(metric.name)}. "
        )
        + caption_conditions(
            pkg,
            metric,
            level,
            any(r[3] == "exploratory" for r in rows),
            metrics=several if len(several) > 1 else None,
            used=rows_used(comparisons),
        )  # fmt: skip
        + other_units(comparisons, analyses)
        + (
            " An interval at another level gives it after the interval."
            if len(set(levels)) > 1
            else ""
        )
        + (
            " Only the comparisons that decide a hypothesis have a verdict"
            + (f" and {'an adjusted' if fixed else 'a'} p" if p_of else "")
            + "; verdicts follow the decision rule of the protocol."
            if undecided
            else " Verdicts follow the decision rule of the protocol."
        )
        + (
            f" {p_name} is the p-value of the test the verdict is read by"
            + (", adjusted across the confirmatory hypotheses" if fixed else "")
            + f"{p_scale(pkg, p_of)}."
            if p_of
            else ""
        )
        + abbreviations_note(rows, pkg),
        [
            "Id",
            "Comparison",
            "Hypothesis",
            "Kind",
            "Estimate",
            f"{width} interval".strip(),
            "Verdict",
            *([p_name] if p_of else []),
            *(["Rows"] if searched else []),
        ],
        rows,
        "llllrcl" + ("r" if p_of else "") + ("l" if searched else ""),
        {
            *[k for c in comparisons for k in (c.comparison_id, *suffixed(c.comparison_id))],
            *[f"{cid}-p" for cid in p_of],
            *[f"{j.hypothesis_id}.verdict" for j in evidence.judgements if j.comparison_ids],
        },
        parts,
    )


def p_scale(pkg, comparison_ids) -> str:
    """How the record says its printed p-values are written, after the family they are adjusted
    in ("; on the two-sided scale …"), in one voice for the table; "" when it does not say or
    says it differently from row to row."""
    held = {d.descriptive_id: d.basis or "" for d in pkg.results.descriptives}
    said = {held.get(f"{c}-p", "").partition(";")[2].strip() for c in comparison_ids}
    one = said.pop() if len(said) == 1 else ""
    return f"; it is {one}" if one else ""


def _lowered(text: str) -> str:
    """A name lowered to sit inside a sentence; one that opens on an id or acronym keeps it."""
    head = text.split(" ", 1)[0]
    if len(head) > 1 and (head[1].isupper() or "-" in head) or PROPER.match(text):
        return text  # an id, an acronym or a person's name ("Poisson regression") keeps it
    return text[:1].lower() + text[1:]


#: The order a table lists treatments in: what is compared against first, then what is proposed,
#: then its variants.
ROLE_ORDER = ("baseline", "control", "proposed", "ablation", "sensitivity")


def rows_used(comparisons: list) -> str:
    """The rows each estimate was computed from, where every one has its count: they are fewer
    than the rows of the split when some have no outcome. "" when a comparison has none."""
    if not comparisons or any(c.n_used is None for c in comparisons):
        return ""
    by_n: dict[int, list[str]] = {}
    for c in comparisons:
        by_n.setdefault(c.n_used, []).append(c.comparison_id)
    return " Rows used: " + "; ".join(f"{_joined(ids)} {n:,}" for n, ids in by_n.items()) + "."


def caption_conditions(
    pkg,
    metric,
    level: float | None,
    explored: bool = False,
    metrics: list | None = None,
    used: str = "",
) -> str:
    """What a reader needs to read the numbers apart from the text: the sign, the direction of
    the metric, what an interval is and what each value is taken over. The design's splits are
    what the planned analyses are taken over; an exploratory row may be taken over other records
    (without some students, over folds of entry groups), so with one in the table the splits are
    said of the other rows only, which its Kind column marks."""
    splits = pkg.design.randomization.splits
    methods = {a.interval for a in pkg.analyses() if a.interval}
    taken = taken_over(splits)
    over = used or (
        (
            f" Rows not marked exploratory are each taken over {taken}."
            if explored
            else f" Each value is taken over {taken}."
        )
        if taken
        else ""
    )
    interval = (
        f" {method}."
        if (method := next(iter(methods), "")).startswith("No interval")
        else f" Intervals are {method[:1].lower() + method[1:]}s."
        if len(methods) == 1
        else (f" Intervals are {level_words(level)} intervals." if level else "")
    )
    # A difference of two groups of rows (more deaths, a higher price) has no better side.
    better = (
        "; "
        + "; ".join(f"{m.direction} {_lowered(m.name)} is better" for m in (metrics or [metric]))
        if fits_models(pkg.protocol.specification)
        else ""
    )
    return f"Estimates are target minus control{better}.{interval}{over}"


def other_units(comparisons: list, analyses: dict) -> str:
    """The exploratory rows whose unit of analysis is not the planned ones', by the record's word
    for it: five rows of COIL's table were taken over the development folds, and its caption only
    said what the rows not marked exploratory were taken over."""

    def unit(a) -> str:
        return (a.unit_of_analysis or "").split(",")[0].strip()

    shown = [
        analyses[k] for k in dict.fromkeys(c.analysis_id for c in comparisons) if k in analyses
    ]
    planned = {unit(a) for a in shown if a.analysis_class != "exploratory"}
    apart: dict[str, list[str]] = {}
    for a in shown:
        if planned and a.analysis_class == "exploratory" and unit(a) and unit(a) not in planned:
            apart.setdefault(unit(a), []).append(a.analysis_id)
    return "".join(
        f" The unit of analysis of {_joined(ids)} is the {u}." for u, ids in apart.items()
    )


def taken_over(splits) -> str:
    """The records each value of a table is taken over, when every split scores as many."""
    if not splits or len({s.n_test for s in splits}) != 1:
        return ""
    records = f"{splits[0].n_test:,} {part_words(splits[0])[1]} records"
    return (
        f"{len(splits)} splits of {records}" if len(splits) > 1 else f"the {records} of the split"
    )


def abbreviations_note(rows: list[list[str]], pkg) -> str:
    """The treatment ids a table's cells use, defined in its caption: a table is read apart from
    the text."""
    cells = " ".join(c for row in rows for c in row)
    used = [
        t
        for t in pkg.protocol.specification.treatments
        if re.search(rf"(?<![\w-]){re.escape(t.treatment_id)}(?![\w-])", cells)
    ]
    if not used:
        return ""
    return (
        " Abbreviations: " + "; ".join(f"{t.treatment_id}, {_lowered(t.name)}" for t in used) + "."
    )


def models_table(evidence: Evidence) -> Table | None:
    pkg = evidence.pkg
    if not fits_models(pkg.protocol.specification):
        return None  # groups of rows: a run gives their difference, never a score of one group
    job_treatment = {j.job_id: j.treatment_id for j in pkg.design.jobs}
    run_treatment = {r.run_id: job_treatment.get(r.job_id, "") for r in pkg.execution.runs}
    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for o in pkg.results.observations:
        if o.value is not None:
            values[(run_treatment.get(o.run_id, ""), o.metric_id)].append(o.value)
    if not values:
        return None
    metrics = [m for m in pkg.protocol.specification.metrics]
    rows = []
    ordered = sorted(
        pkg.protocol.specification.treatments,
        key=lambda t: ROLE_ORDER.index(t.role) if t.role in ROLE_ORDER else len(ROLE_ORDER),
    )
    extra = beside_quantities(pkg, sealed_shown=len(pkg.design.randomization.splits or []) == 1)
    for t in ordered:
        cells = [t.treatment_id, t.name]
        counts = set()
        for m in metrics:
            vs = values.get((t.treatment_id, m.metric_id), [])
            counts.add(len(vs))
            cells.append(_num(sum(vs) / len(vs)) if vs else "")
        cells += [_num(by[t.treatment_id]) if t.treatment_id in by else "" for *_, by in extra]
        cells.append(str(max(counts) if counts else 0))
        rows.append(cells)
    splits = pkg.design.randomization.splits
    blank = any(c == "" for r in rows for c in r)
    return Table(
        "tab:models",
        "Mean of each treatment over its runs"
        + (
            (f", one run on each of {len(splits)} splits" if len(splits) > 1 else ", one run each")
            if splits
            else ""
        )
        # the rows the values are read on: the text gives the model means of the development
        # folds and of the sealed rows, so a table that says neither leaves the reader to guess
        + (f", over {taken}" if (taken := taken_over(splits)) and len(splits) == 1 else "")
        + (
            f" ({splits[0].n_test:,} {part_words(splits[0])[1]} records each)"
            if taken and len(splits) > 1
            else ""
        )
        + ". "
        + "; ".join(f"{m.name}: {m.direction} is better" for m in metrics)
        + "".join(f"; {_lowered(q)}: best at {best:g}" for q, best, _ in extra)
        + f". Treatments are listed by role: {', '.join(dict.fromkeys(map(role_said, ordered)))}."
        # a constant prediction has no calibration slope
        + (" An empty cell is a value the record does not hold." if blank else ""),
        [
            "Id",
            "Treatment",
            *[m.name for m in metrics],
            *[q[:1].upper() + q[1:] for q, _, _ in extra],
            "Runs",
        ],
        rows,
        "ll" + "r" * (len(metrics) + len(extra)) + "r",
        {
            *[o.observation_id for o in pkg.results.observations],
            *[k for _, _, by in extra for k in by.keys_of.values()],
            *[
                d.descriptive_id
                for d in pkg.results.descriptives
                for t in pkg.protocol.specification.treatments
                for m in metrics
                if t.treatment_id in d.descriptive_id and m.metric_id in d.descriptive_id
            ],
        },
    )


class _ByTreatment(dict):
    """A quantity's value by treatment id, with the ledger key each value comes from."""

    keys_of: dict[str, str]


def beside_quantities(
    pkg, sealed_shown: bool, study: str | None = None
) -> list[tuple[str, float, _ByTreatment]]:
    """The quantities the record reports beside each treatment that have no better side but a
    best value (a calibration slope is best at 1): descriptives that name their treatment, the
    quantity and its best value (``treatment_id``, ``quantity``, ``best_at``), on the part the
    table shows: the sealed rows when the table shows one run each, else the development rows.
    An outside review of I05: the paper spoke of the accuracy of probabilities and printed no
    calibration, though the record held it. ``study``: of one study of a package of several."""
    want = "sealed" if sealed_shown else "development"
    found: dict[str, tuple[float, _ByTreatment]] = {}
    for d in pkg.results.descriptives:
        extra = d.model_extra or {}
        q, best, tid = extra.get("quantity"), extra.get("best_at"), extra.get("treatment_id")
        if study is not None and extra.get("study_id") != study:
            continue
        if not q or best is None or not tid or extra.get("part", want) != want:
            continue
        by = found.setdefault(str(q), (float(best), _ByTreatment()))[1]
        if not hasattr(by, "keys_of"):
            by.keys_of = {}
        by[str(tid)] = d.value
        by.keys_of[str(tid)] = d.descriptive_id
    return [(q, best, by) for q, (best, by) in found.items()]


def flow_table(evidence: Evidence) -> Table | None:
    """The rows left after each filtering step: a table, since a flow is read as numbers."""
    pkg = evidence.pkg
    flow = pf.flow_figure(pkg)
    if flow is None:
        return None
    header, rows = pf.flow_cells(flow)
    searched = bool((pkg.model_extra or {}).get("research_tree"))
    return Table(
        "tab:flow",
        "Rows that remain after each filtering step of the analysis"
        + (" on the confirmation half" if searched else "")
        + ". Removed is the difference from the step before.",
        header,
        rows,
        "l" * (len(header) - 2) + "rr",
        {k for sid in flow.source_ids for k in (sid, *suffixed(sid)) if k in evidence.ledger},
    )


def tables(evidence: Evidence) -> dict[str, Table]:
    if several(evidence.pkg):
        from logos_writing import exhibits_studies

        return {t.key: t for t in exhibits_studies.tables(evidence)}
    out = [t for t in (main_table(evidence), models_table(evidence), flow_table(evidence)) if t]
    return {t.key: t for t in out}


#: The supplementary table that holds the results by group (``verbalize.SUPPLEMENTARY``).
BY_GROUP = "S2"


def suffixed(key: str) -> tuple[str, ...]:
    return (f"{key}.ci", f"{key}.lo", f"{key}.hi", f"{key}.n")


def shown(evidence: Evidence) -> dict[str, set[str]]:
    """Each table and figure, with the ledger keys whose values it shows."""
    pkg = evidence.pkg
    out = {k: t.keys for k, t in tables(evidence).items()}
    metric_of = {o.observation_id: o.metric_id for o in pkg.results.observations}
    for e in pf.plan(pkg):
        if e.appendix:
            continue
        keys = set(e.marks)  # what only this figure shows is in no table
        for f in e.panels:
            keys |= {
                k for sid in f.source_ids for k in (sid, *suffixed(sid)) if k in evidence.ledger
            }
            # A figure of runs also shows their summaries: the means of the same metric.
            metrics = {metric_of[sid] for sid in f.source_ids if sid in metric_of}
            keys |= {
                d.descriptive_id
                for d in pkg.results.descriptives
                if any(m in d.descriptive_id for m in metrics)
            }
        out[e.key] = keys
    # The supplementary table of results by group, named in the text by its number: it shows
    # every result by group the record counts (v142 pointed its shares at Table 2).
    by_group = {
        k
        for d in pkg.results.descriptives
        if d.analysis_id and d.n is not None
        for k in (d.descriptive_id, *suffixed(d.descriptive_id))
        if k in evidence.ledger
    }
    if several(pkg):
        # the comparisons no table of the text holds stand in the same supplementary table
        printed = set().union(*(t.keys for t in tables(evidence).values()))
        by_group |= {
            k
            for c in pkg.results.comparisons
            for k in (c.comparison_id, *suffixed(c.comparison_id))
            if k in evidence.ledger and k not in printed
        }
    if by_group:
        out[f"Supplementary Table {BY_GROUP}"] = by_group
    return out


def figure_caption(figure: FigureData, pkg: ExperimentResultPackage) -> str:
    """A figure's caption: its title, then what its marks show and what each id means, so the
    figure reads apart from the text."""
    parts = [figure.title.rstrip(".") + "."]
    axis = _lowered(figure.y.label) + (f" ({figure.y.unit})" if figure.y.unit else "")
    metric = next(
        (m for m in pkg.protocol.specification.metrics if m.name.lower() in axis.lower()), None
    )
    kept = [r for r in figure.rows if _number(r.get(figure.y.field)) is not None]
    if figure.chart == "interval":
        parts.append("Points are estimates and bars their intervals.")
        if any(r.get("margin") is not None for r in figure.rows):
            parts.append("The dotted lines mark the margin the plan decided by.")
    elif figure.chart in ("bar", "line", "scatter", "box"):
        parts.append(f"The vertical axis is {axis}; the horizontal, {_lowered(figure.x.label)}.")
        if figure.chart == "bar" and not figure.group and _spread(kept, figure.y.field):
            how = (
                "their intervals"
                if any(r.get("ci_low") is not None for r in kept)
                else "one standard deviation each way"
            )
            parts.append(f"Points are means and bars {how}; n is the records in each group.")
    if metric is not None and fits_models(pkg.protocol.specification):
        parts.append(f"{metric.direction[:1].upper()}{metric.direction[1:]} is better.")
    cells = [[str(v) for v in r.values() if v is not None] for r in figure.rows]
    note = abbreviations_note(cells, pkg)
    return " ".join(parts) + note


def figure_keys(pkg: ExperimentResultPackage) -> list[str]:
    """The figures the text names: the paper's main figures. The rest go to the appendix, which
    code writes (``appendix_figures``)."""
    return [e.key for e in pf.plan(pkg) if not e.appendix]


def exhibit_of(pkg: ExperimentResultPackage, key: str) -> pf.Exhibit | None:
    return next((e for e in pf.plan(pkg) if e.key == key), None)


def appendix_figures(pkg: ExperimentResultPackage) -> list[pf.Exhibit]:
    return [e for e in pf.plan(pkg) if e.appendix]


def exhibit_caption(pkg: ExperimentResultPackage, key: str, language: str = "en") -> str:
    """The caption of a paper figure by its key: a figure of a known kind reads from its rows, one
    without a kind as its chart does."""
    e = exhibit_of(pkg, key)
    if e is None:
        return ""
    if e.layout == "plain":
        return figure_caption(e.lead, pkg)
    if e.layout == "calibration":
        # its marks are named by the models' ids, defined here as in a table
        cells = [[str(r.get("treatment_id"))] for f in e.panels for r in f.rows]
        return pf.caption(e, pkg, language) + abbreviations_note(cells, pkg)
    if e.layout == "decisions":
        return pf.caption(e, pkg, language) + abbreviations_note(
            [[f.x.label] for f in e.panels], pkg
        )
    return pf.caption(e, pkg, language)


def render_exhibit(pkg: ExperimentResultPackage, key: str, fmt: str, language: str = "en") -> bytes:
    """The paper figure ``key`` drawn from the package, as PDF (LaTeX) or PNG (Markdown)."""
    e = exhibit_of(pkg, key)
    if e is None:
        raise KeyError(key)
    if e.layout == "plain":
        return draw(e.lead, fmt)
    fig = pf.build(e, pkg, language)  # selects the Agg backend before pyplot is used
    from matplotlib import pyplot as plt

    buffer = io.BytesIO()
    fig.savefig(buffer, format=fmt, dpi=200, metadata=_metadata(fmt), bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def repeated_figures(evidence: Evidence) -> list[str]:
    """The figures every value of which a table already shows: each datum is shown once, in
    the text, a table or a figure (Gastel and Day, ch. 15), so the table stands and the figure
    is left out of the paper. The main result drawn with its intervals stays, and the first figure
    when none would be left: a reader sees at a glance how the intervals stand to zero and the
    margin, which the rows of a table do not show."""
    seen = shown(evidence)
    in_tables = set().union(*(seen[k] for k in tables(evidence))) if tables(evidence) else set()
    keys = figure_keys(evidence.pkg)
    repeated = [k for k in keys if seen.get(k) and seen[k] <= in_tables]
    main = {e.key for e in pf.plan(evidence.pkg) if e.layout == "result"}
    return repeated[1:] if repeated == keys else [k for k in repeated if k not in main]


def exhibits_file(evidence: Evidence, spell: Callable[[str], str] = str) -> dict:
    """The tables and figures the paper may show, as a reader of the draft sees them: each
    table's caption, header and rows, and each figure's caption with its image (PNG, base64).
    A figure every value of which a table already shows is left out, as in the paper.
    ``spell``: the paper's one spelling, which its text is printed in too."""
    import base64

    pkg = evidence.pkg
    left_out = set(repeated_figures(evidence))
    return {
        "tables": [
            {
                "key": t.key,
                "caption": spell(t.caption),
                "header": [spell(h) for h in t.header],
                "rows": [[spell(c) for c in row] for row in t.rows],
                "align": t.align,
            }
            for t in tables(evidence).values()
        ],
        "figures": [
            {
                "key": key,
                "caption": spell(exhibit_caption(pkg, key)),
                "png": base64.b64encode(render_exhibit(pkg, key, "png")).decode(),
            }
            for key in figure_keys(pkg)
            if key not in left_out
        ]
        if several(pkg)
        else [
            {
                "key": f"fig:{f.figure_id}",
                "caption": spell(figure_caption(f, pkg)),
                "png": base64.b64encode(draw(f, "png")).decode(),
            }
            for f in pkg.figures
            if f.chart != "table" and f"fig:{f.figure_id}" not in left_out
        ],
    }


def draw(figure: FigureData, fmt: str = "pdf") -> bytes:
    """The figure drawn from its own data, as PDF (for LaTeX) or PNG (for Markdown)."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    rows = figure.rows
    x, y, group = figure.x.field, figure.y.field, figure.group
    # a row takes its height only where each is a line of the figure
    height = 3.4 if figure.chart == "line" else max(3.4, 0.45 * len(rows) + 1.4)
    fig, ax = plt.subplots(figsize=(6.0, height))
    if figure.chart == "interval":
        # one row per analysis, named by its label; the horizontal axis is the estimate. A row
        # with no computed estimate or interval (not computed, hidden) has nothing to draw.
        rows = [
            r
            for r in rows
            if all(_number(r.get(k)) is not None for k in ("estimate", "ci_low", "ci_high"))
        ]
        labels = [str(r.get(x, "")) for r in rows]
        est = [float(r["estimate"]) for r in rows]
        lo = [float(r["ci_low"]) for r in rows]
        hi = [float(r["ci_high"]) for r in rows]
        pos = list(range(len(rows)))[::-1]
        ax.errorbar(
            est,
            pos,
            xerr=[
                [e - lo_ for e, lo_ in zip(est, lo, strict=True)],
                [hi_ - e for e, hi_ in zip(est, hi, strict=True)],
            ],
            fmt="o",
            color="#1f4e79",
            capsize=4,
        )
        null = next((float(r["null_value"]) for r in rows if r.get("null_value") is not None), 0.0)
        ax.axvline(null, color="#888888", linewidth=0.8, linestyle="--")
        margin = next((abs(float(r["margin"])) for r in rows if r.get("margin") is not None), None)
        if margin:
            for side in (null - margin, null + margin):
                ax.axvline(side, color="#b5651d", linewidth=0.9, linestyle=":")
            ax.plot([], [], color="#b5651d", linestyle=":", label=f"margin, ±{margin:g}")
            ax.legend(fontsize=7, frameon=False, loc="best")
        ax.set_yticks(pos, [textwrap.fill(label, 28) for label in labels])
        ax.set_xlabel(_axis(figure.y.label, figure.y.unit))
    elif figure.chart == "table" and rows and y in rows[0]:
        # the rows left after each step, one block of steps for each program
        rows = [r for r in rows if _number(r.get(y)) is not None]
        several = bool(group) and len({r.get(group) for r in rows}) > 1
        names = [f"{r.get(group)}: {r.get(x)}" if several else str(r.get(x)) for r in rows]
        counts = [float(r[y]) for r in rows]
        pos = list(range(len(rows)))[::-1]
        ax.barh(pos, counts, color="#1f4e79")
        ax.set_yticks(pos, [textwrap.fill(name, 30) for name in names])
        for p, n in zip(pos, counts, strict=True):
            ax.text(n, p, f" {n:,.0f}", va="center", fontsize=8)
        ax.set_xlim(0, max(counts, default=1) * 1.15)
        ax.set_xlabel(_axis(figure.y.label, figure.y.unit))
    elif figure.chart in ("bar", "line", "scatter", "box"):
        series: dict[str, list[tuple[object, float]]] = defaultdict(list)
        for r in rows:
            if _number(r.get(y)) is None:
                continue
            series[str(r.get(group)) if group else ""].append((r.get(x), float(r[y])))  # type: ignore[arg-type]
        cats = list(dict.fromkeys(str(r.get(x)) for r in rows))
        index = {c: i for i, c in enumerate(cats)}
        kept = [r for r in rows if _number(r.get(y)) is not None]
        spread = _spread(kept, y) if figure.chart == "bar" and not group else None
        if spread is not None:
            # a mean with its spread, and how many records each group holds
            names = [
                f"{figure.x.label} = {r.get(x)}" + (f"\n(n = {r['n']:g})" if r.get("n") else "")
                for r in kept
            ]
            ax.errorbar(
                range(len(kept)),
                [float(r[y]) for r in kept],
                yerr=[[s[0] for s in spread], [s[1] for s in spread]],
                fmt="o",
                color="#1f4e79",
                capsize=5,
            )
            ax.set_xticks(range(len(kept)), names)
            ax.set_xlim(-0.6, len(kept) - 0.4)
        elif figure.chart == "bar" and not group:
            pts = series[""]
            ax.bar([str(p[0]) for p in pts], [p[1] for p in pts], color="#1f4e79")
            ax.tick_params(axis="x", labelrotation=45 if len(pts) > 6 else 0)
        elif figure.chart == "box":
            data = [[v for xv, v in series[""] if str(xv) == c] for c in cats]
            ax.boxplot(data, tick_labels=cats)
        else:
            n = max(len(series), 1)
            # a curve is drawn on the scale of its numbers; a few named points each have a place
            numeric = figure.chart == "line"
            numeric &= all(_number(p[0]) is not None for pts in series.values() for p in pts)
            for k, (name, pts) in enumerate(series.items()):
                offset = (k - (n - 1) / 2) * 0.08 if figure.chart == "scatter" else 0
                xs = [p[0] if numeric else index[str(p[0])] + offset for p in pts]
                style = "o" if figure.chart == "scatter" else "-o"
                ax.plot(
                    xs,
                    [p[1] for p in pts],
                    style,
                    label=(f"{group} {name}" if name.isdigit() else name) if group else None,
                    markersize=4,
                )
            if not numeric or len(cats) <= 10:
                ax.set_xticks([float(c) for c in cats] if numeric else range(len(cats)), cats)
            if numeric and all(v >= 0 for pts in series.values() for _, v in pts):
                # a cut axis makes a small gap look large
                ax.set_ylim(0, 1.08 * max(v for pts in series.values() for _, v in pts) or 1)
            if y == "difference":
                ax.axhline(0, color="#888888", linewidth=0.8, linestyle="--")
            if group:
                ax.legend(
                    fontsize=7,
                    frameon=False,
                    ncols=min(n, 5),
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.2),
                )
        if spread is None:  # the points' own labels already name the axis
            ax.set_xlabel(_axis(figure.x.label, figure.x.unit))
        ax.set_ylabel(_axis(figure.y.label, figure.y.unit))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format=fmt, dpi=200, metadata=_metadata(fmt), bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def _spread(rows: list[dict], y: str) -> list[tuple[float, float]] | None:
    """How far each point's bar reaches below and above it, from the figure's own rows: their
    interval when they carry one, else one standard deviation; None when a row has neither."""
    out: list[tuple[float, float]] = []
    for r in rows:
        point = _number(r.get(y))
        low, high, sd = (_number(r.get(k)) for k in ("ci_low", "ci_high", "sd"))
        if point is None:
            return None
        if low is not None and high is not None:
            out.append((point - low, high - point))
        elif sd is not None:
            out.append((sd, sd))
        else:
            return None
    return out or None


def _number(value: object) -> float | None:
    """A cell as a number, or None when it is not one (a label, a missing value)."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _metadata(fmt: str) -> dict[str, None]:
    # Without a creation date the same data always gives the same bytes.
    return {"CreationDate": None} if fmt == "pdf" else {}


def _axis(label: str, unit: str | None) -> str:
    return textwrap.fill(f"{label} ({unit})" if unit else label, 38)
