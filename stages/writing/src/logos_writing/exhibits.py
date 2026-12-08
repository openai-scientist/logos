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
from logos_writing.evidence import VERDICT_WORDS, Evidence, level_words, part_words
from logos_writing.style import PROPER
from logos_writing.tokens import MINUS


@dataclass
class Table:
    key: str  # tab:<id>
    caption: str
    header: list[str]
    rows: list[list[str]]
    align: str  # one letter per column: l, r or c
    #: The ledger keys whose values the table shows: a sentence pointing at it prints one.
    keys: set[str] = field(default_factory=set)


def _num(value: float | None, places: int = 3, signed: bool = False) -> str:
    if value is None:
        return ""
    text = f"{value:+.{places}f}" if signed else f"{value:.{places}f}"
    return text.replace("-", MINUS)


def main_table(evidence: Evidence) -> Table | None:
    pkg = evidence.pkg
    comparisons = pkg.results.comparisons
    if not comparisons:
        return None
    analyses = {a.analysis_id: a for a in pkg.analyses()}
    verdict_of: dict[str, str] = {}
    for j in evidence.judgements:
        for cid in j.comparison_ids:
            verdict_of[cid] = VERDICT_WORDS[j.verdict]
    # a run that explored first says which round each result came from: every comparison here was
    # computed on the confirmation rows, the search's own estimates are in the methods
    searched = bool((pkg.model_extra or {}).get("research_tree"))
    rows = []
    # The table's level is the one most of its intervals have.
    levels = [c.ci_level for c in comparisons if c.ci_level]
    level = max(set(levels), key=levels.count) if levels else None
    for c in comparisons:
        a = analyses.get(c.analysis_id)
        hyp = ", ".join(a.hypothesis_ids) if a and a.hypothesis_ids else ""
        kind = (
            "exploratory"
            if a and a.analysis_class == "exploratory"
            else {"primary": "planned", "robustness": "robustness", "component": "component"}[
                c.role
            ]
        )
        interval = f"[{_num(c.ci_low)}, {_num(c.ci_high)}]" if c.ci_low is not None else ""
        if interval and c.ci_level and c.ci_level != level:
            # An interval at another level than the table's says so in its own cell.
            interval += f" ({level_words(c.ci_level)})"
        rows.append(
            [
                c.comparison_id,
                c.label,
                hyp,
                kind,
                _num(c.estimate, signed=True),
                interval,
                verdict_of.get(c.comparison_id, ""),
                *([f"confirmation, round {pkg.version}"] if searched else []),
            ]
        )
    width = level_words(level) if level else ""
    metric = next(
        (m for m in pkg.protocol.specification.metrics if m.primary),
        pkg.protocol.specification.metrics[0],
    )
    return Table(
        "tab:main",
        f"Comparisons in {_lowered(metric.name)}. "
        + caption_conditions(pkg, metric, level, any(r[3] == "exploratory" for r in rows))
        + (
            " An interval at another level gives it after the interval."
            if len(set(levels)) > 1
            else ""
        )
        + " Verdicts follow the decision rule of the protocol."
        + abbreviations_note(rows, pkg),
        [
            "Id",
            "Comparison",
            "Hypothesis",
            "Kind",
            "Estimate",
            f"{width} interval".strip(),
            "Verdict",
            *(["Rows"] if searched else []),
        ],
        rows,
        "llllrcl" + ("l" if searched else ""),
        {
            *[k for c in comparisons for k in (c.comparison_id, *suffixed(c.comparison_id))],
            *[f"{j.hypothesis_id}.verdict" for j in evidence.judgements if j.comparison_ids],
        },
    )


def _lowered(text: str) -> str:
    """A name lowered to sit inside a sentence; one that opens on an id or acronym keeps it."""
    head = text.split(" ", 1)[0]
    if len(head) > 1 and (head[1].isupper() or "-" in head) or PROPER.match(text):
        return text  # an id, an acronym or a person's name ("Poisson regression") keeps it
    return text[:1].lower() + text[1:]


#: The order a table lists treatments in: what is compared against first, then what is proposed,
#: then its variants.
ROLE_ORDER = ("baseline", "control", "proposed", "ablation", "sensitivity")


def caption_conditions(pkg, metric, level: float | None, explored: bool = False) -> str:
    """What a reader needs to read the numbers apart from the text: the sign, the direction of
    the metric, what an interval is and what each value is taken over. The design's splits are
    what the planned analyses are taken over; an exploratory row may be taken over other records
    (without some students, over folds of entry groups), so with one in the table the splits are
    said of the other rows only, which its Kind column marks."""
    splits = pkg.design.randomization.splits
    methods = {a.interval for a in pkg.analyses() if a.interval}
    over = (
        (
            f" Rows not marked exploratory are each taken over {len(splits)} splits of "
            f"{splits[0].n_test} {part_words(splits[0])[1]} records."
            if explored
            else f" Each value is taken over {len(splits)} splits of "
            f"{splits[0].n_test} {part_words(splits[0])[1]} records."
        )
        if splits and len({s.n_test for s in splits}) == 1
        else ""
    )
    interval = (
        f" Intervals are {next(iter(methods))[:1].lower() + next(iter(methods))[1:]}s."
        if len(methods) == 1
        else (f" Intervals are {level_words(level)} intervals." if level else "")
    )
    return (
        f"Estimates are target minus control; {metric.direction} {_lowered(metric.name)} is "
        f"better.{interval}{over}"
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
    for t in ordered:
        cells = [t.treatment_id, t.name]
        counts = set()
        for m in metrics:
            vs = values.get((t.treatment_id, m.metric_id), [])
            counts.add(len(vs))
            cells.append(_num(sum(vs) / len(vs)) if vs else "")
        cells.append(str(max(counts) if counts else 0))
        rows.append(cells)
    splits = pkg.design.randomization.splits
    return Table(
        "tab:models",
        "Mean of each treatment over its runs"
        + (f", one run on each of {len(splits)} splits" if splits else "")
        + ". "
        + "; ".join(f"{m.name}: {m.direction} is better" for m in metrics)
        + ". Treatments are listed baseline first, then proposed, then variants.",
        ["Id", "Treatment", *[m.name for m in metrics], "Runs"],
        rows,
        "ll" + "r" * len(metrics) + "r",
        {
            *[o.observation_id for o in pkg.results.observations],
            *[
                d.descriptive_id
                for d in pkg.results.descriptives
                for t in pkg.protocol.specification.treatments
                for m in metrics
                if t.treatment_id in d.descriptive_id and m.metric_id in d.descriptive_id
            ],
        },
    )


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
    if metric is not None:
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
    return figure_caption(e.lead, pkg) if e.layout == "plain" else pf.caption(e, pkg, language)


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
    is left out of the paper."""
    seen = shown(evidence)
    in_tables = set().union(*(seen[k] for k in tables(evidence))) if tables(evidence) else set()
    return [k for k in figure_keys(evidence.pkg) if seen.get(k) and seen[k] <= in_tables]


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
    fig, ax = plt.subplots(figsize=(6.0, max(3.4, 0.45 * len(rows) + 1.4)))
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
            for k, (name, pts) in enumerate(series.items()):
                offset = (k - (n - 1) / 2) * 0.08 if figure.chart == "scatter" else 0
                xs = [index[str(p[0])] + offset for p in pts]
                style = "o" if figure.chart == "scatter" else "-o"
                ax.plot(
                    xs,
                    [p[1] for p in pts],
                    style,
                    label=f"{group} {name}" if group else None,
                    markersize=4,
                )
            ax.set_xticks(range(len(cats)), cats)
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
