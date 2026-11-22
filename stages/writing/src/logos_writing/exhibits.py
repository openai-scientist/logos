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

from logos_writing.evidence import VERDICT_WORDS, Evidence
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
    rows = []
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
        rows.append(
            [
                c.comparison_id,
                c.label,
                hyp,
                kind,
                _num(c.estimate, signed=True),
                interval,
                verdict_of.get(c.comparison_id, ""),
            ]
        )
    level = next((c.ci_level for c in comparisons if c.ci_level), None)
    width = f"{level:.0%}" if level else ""
    metric = next(
        (m for m in pkg.protocol.specification.metrics if m.primary),
        pkg.protocol.specification.metrics[0],
    )
    return Table(
        "tab:main",
        f"Comparisons in {_lowered(metric.name)}. "
        + caption_conditions(pkg, metric, level)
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
        ],
        rows,
        "llllrcl",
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


def caption_conditions(pkg, metric, level: float | None) -> str:
    """What a reader needs to read the numbers apart from the text: the sign, the direction of
    the metric, what an interval is and what each value is taken over."""
    splits = pkg.design.randomization.splits
    methods = {a.interval for a in pkg.analyses() if a.interval}
    over = (
        f" Each value is taken over {len(splits)} splits of {splits[0].n_test} test records."
        if splits and len({s.n_test for s in splits}) == 1
        else ""
    )
    interval = (
        f" Intervals are {next(iter(methods))[:1].lower() + next(iter(methods))[1:]}s."
        if len(methods) == 1
        else (f" Intervals are {level:.0%} intervals." if level else "")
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


def tables(evidence: Evidence) -> dict[str, Table]:
    out = [t for t in (main_table(evidence), models_table(evidence)) if t]
    return {t.key: t for t in out}


def suffixed(key: str) -> tuple[str, ...]:
    return (f"{key}.ci", f"{key}.lo", f"{key}.hi", f"{key}.n")


def shown(evidence: Evidence) -> dict[str, set[str]]:
    """Each table and figure, with the ledger keys whose values it shows."""
    pkg = evidence.pkg
    out = {k: t.keys for k, t in tables(evidence).items()}
    metric_of = {o.observation_id: o.metric_id for o in pkg.results.observations}
    for f in pkg.figures:
        if f.chart == "table":
            continue
        keys = {k for sid in f.source_ids for k in (sid, *suffixed(sid)) if k in evidence.ledger}
        # A figure of runs also shows their summaries: the means of the same metric.
        metrics = {metric_of[sid] for sid in f.source_ids if sid in metric_of}
        keys |= {
            d.descriptive_id
            for d in pkg.results.descriptives
            if any(m in d.descriptive_id for m in metrics)
        }
        out[f"fig:{f.figure_id}"] = keys
    return out


def figure_caption(figure: FigureData, pkg: ExperimentResultPackage) -> str:
    """A figure's caption: its title, then what its marks show and what each id means, so the
    figure reads apart from the text."""
    parts = [figure.title.rstrip(".") + "."]
    axis = _lowered(figure.y.label) + (f" ({figure.y.unit})" if figure.y.unit else "")
    metric = next(
        (m for m in pkg.protocol.specification.metrics if m.name.lower() in axis.lower()), None
    )
    if figure.chart == "interval":
        parts.append("Points are estimates and bars their intervals.")
    elif figure.chart in ("bar", "line", "scatter", "box"):
        parts.append(f"The vertical axis is {axis}; the horizontal, {_lowered(figure.x.label)}.")
    if metric is not None:
        parts.append(f"{metric.direction[:1].upper()}{metric.direction[1:]} is better.")
    cells = [[str(v) for v in r.values() if v is not None] for r in figure.rows]
    note = abbreviations_note(cells, pkg)
    return " ".join(parts) + note


def figure_keys(pkg: ExperimentResultPackage) -> list[str]:
    return [f"fig:{f.figure_id}" for f in pkg.figures if f.chart != "table"]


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

    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    rows = figure.rows
    x, y, group = figure.x.field, figure.y.field, figure.group
    if figure.chart == "interval":
        labels = [str(r.get(y, "")) for r in rows]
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
        ax.axvline(0, color="#888888", linewidth=0.8, linestyle="--")
        ax.set_yticks(pos, [textwrap.fill(label, 28) for label in labels])
        ax.set_xlabel(_axis(figure.x.label, figure.x.unit))
    elif figure.chart in ("bar", "line", "scatter", "box"):
        series: dict[str, list[tuple[object, float]]] = defaultdict(list)
        for r in rows:
            if r.get(y) is None:
                continue
            series[str(r.get(group)) if group else ""].append((r.get(x), float(r[y])))  # type: ignore[arg-type]
        cats = list(dict.fromkeys(str(r.get(x)) for r in rows))
        index = {c: i for i, c in enumerate(cats)}
        if figure.chart == "bar" and not group:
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
        ax.set_xlabel(_axis(figure.x.label, figure.x.unit))
        ax.set_ylabel(_axis(figure.y.label, figure.y.unit))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format=fmt, dpi=200, metadata=_metadata(fmt), bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def _metadata(fmt: str) -> dict[str, None]:
    # Without a creation date the same data always gives the same bytes.
    return {"CreationDate": None} if fmt == "pdf" else {}


def _axis(label: str, unit: str | None) -> str:
    return textwrap.fill(f"{label} ({unit})" if unit else label, 38)
