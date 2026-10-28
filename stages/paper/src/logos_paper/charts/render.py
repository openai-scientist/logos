"""Draws the figures of the paper.

A figure is drawn with ``matplotlib.figure.Figure`` and never through pyplot, whose global state is
not safe when the engine runs steps in threads. Every number a drawing uses is read through a
``Ledger``, which records the pointer it came from, so ``figure_problems`` can compare the drawn
value with its record afterwards. The palette is the colour-blind-safe set of Okabe and Ito."""

from __future__ import annotations

import io
import re
import textwrap
from collections.abc import Callable
from typing import Any

from logos_analysis.registry.core import CI_LEVEL
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from logos_paper.charts.model import Rendered, RenderInput, objects_of
from logos_paper.facts import render as render_fact
from logos_paper.facts import resolve

BLACK = "#000000"
ORANGE = "#E69F00"
SKY = "#56B4E9"
GREEN = "#009E73"
BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREY = "#999999"

_DPI = 200
_COLUMN = 6.5  # inches
_INTERVAL_90 = 0.90
_THICK, _THIN = 6.0, 1.5


class Ledger:
    """Reads the numbers of a drawing from the documents and records where each came from."""

    def __init__(self, objects: dict[str, Any]) -> None:
        self.objects = objects
        self.drawn: list[dict[str, Any]] = []

    def read(self, pointer: str, label: str) -> Any:
        value = resolve(pointer, self.objects)
        self.drawn.append({"pointer": pointer, "value": value, "label": label})
        return value

    def difference(self, pointers: tuple[str, str], label: str) -> Any:
        first, second = (resolve(p, self.objects) for p in pointers)
        value = first - second
        self.drawn.append(
            {
                "pointer": f"derived:{pointers[0]}-{pointers[1]}",
                "value": value,
                "label": label,
                "from": list(pointers),
                "formula": "difference",
            }
        )
        return value

    def negation(self, pointer: str, label: str) -> Any:
        value = -resolve(pointer, self.objects)
        self.drawn.append(
            {
                "pointer": f"derived:-{pointer}",
                "value": value,
                "label": label,
                "from": [pointer],
                "formula": "negation",
            }
        )
        return value


def _size(inp: RenderInput) -> float:
    return 8.0 + inp.variant


def _wrap(text: str, width: int, variant: int = 0) -> str:
    """Wrapped text; a larger variant wraps sooner."""
    return "\n".join(
        textwrap.wrap(text, max(8, width - 4 * variant), break_on_hyphens=False) or [""]
    )


def _new_figure(width: float, height: float) -> Figure:
    fig = Figure(figsize=(width, height), dpi=_DPI)
    FigureCanvasAgg(fig)
    return fig


def _finish(fig: Figure, ledger: Ledger, elements: dict[str, bool], caption: str) -> Rendered:
    png, pdf = io.BytesIO(), io.BytesIO()
    fig.savefig(png, format="png", dpi=_DPI, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(pdf, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    return Rendered(
        png=png.getvalue(),
        pdf=pdf.getvalue(),
        drawn=ledger.drawn,
        elements=elements,
        caption=caption,
    )


def _hypothesis(inp: RenderInput) -> tuple[int, dict[str, Any]]:
    hid = inp.slot.get("hypothesis_id")
    for index, hypothesis in enumerate(inp.plan.hypotheses):
        if hypothesis.get("id") == hid:
            return index, hypothesis
    raise KeyError(f"the plan holds no hypothesis {hid}")


# -- estimate with intervals ----------------------------------------------------------------------


def _fork_name(inp: RenderInput, hid: str, experiment_id: str) -> str:
    forks = (inp.plan.robustness.get(hid) or {}).get("forks") or []
    for fork in forks:
        if (fork.get("program") or {}).get("experiment_id") == experiment_id:
            return str(fork.get("name") or experiment_id)
    return experiment_id


def estimate_rows(inp: RenderInput) -> list[tuple[str, str, str]]:
    """The estimates of a hypothesis as ``(label, base pointer, metric)``: the main one, each
    robustness fork and the external validation on the scale of the main one."""
    hid = inp.slot["hypothesis_id"]
    entry = inp.bundle.tables_and_figures[inp.entry_index]
    main = (
        "Main analysis",
        f"bundle:/tables_and_figures/{inp.entry_index}/data",
        str((entry.get("data") or {}).get("metric") or ""),
    )
    forks: list[tuple[str, str, str]] = []
    validation: list[tuple[str, str, str]] = []
    for index, item in enumerate(inp.bundle.robustness):
        estimate = item.get("estimate")
        if item.get("hypothesis_id") != hid or not estimate:
            continue
        if estimate.get("ci_low") is None or estimate.get("ci_high") is None:
            continue
        base = f"bundle:/robustness/{index}/estimate"
        metric = str(estimate.get("metric") or "")
        if item.get("kind") == "fork":
            name = _fork_name(inp, hid, str(item.get("experiment_id")))
            forks.append((name, base, metric))
        elif item.get("kind") == "validation":
            validation.append(("Validation source", base, metric))
    # An estimate on another scale (a rank-based fork of a regression) shares no axis with the
    # main one; Table 2 reports it.
    return [r for r in [main, *forks, *validation] if not r[2] or not main[2] or r[2] == main[2]]


def draw_estimate_interval(inp: RenderInput) -> Rendered:
    h_index, hypothesis = _hypothesis(inp)
    hid = hypothesis["id"]
    ledger = Ledger(objects_of(inp.bundle, inp.plan))
    size = _size(inp)
    rows = estimate_rows(inp)
    main_metric = rows[0][2]
    sesoi_at = f"plan:/hypotheses/{h_index}/decision_rule/sesoi"
    sesoi = ledger.read(sesoi_at, f"{hid} smallest effect of interest")
    lower = ledger.negation(sesoi_at, f"{hid} lower edge of the smallest effect of interest")
    measure = str((hypothesis.get("estimand") or {}).get("summary_measure") or "Estimate")

    fig = _new_figure(_COLUMN * (1 + 0.25 * inp.variant), 1.9 + 0.55 * len(rows))
    ax = fig.add_subplot()
    ax.tick_params(labelsize=size)
    lows: list[float] = [lower, 0.0]
    highs: list[float] = [sesoi, 0.0]
    tick_labels: list[str] = []
    counts: list[int] = []
    for y, (label, base, metric) in enumerate(rows):
        name = f"{hid} {label}"
        value = ledger.read(f"{base}/value", f"{name} estimate")
        low95 = ledger.read(f"{base}/ci_low", f"{name} lower bound of the interval")
        high95 = ledger.read(f"{base}/ci_high", f"{name} upper bound of the interval")
        low90 = ledger.read(f"{base}/ci90_low", f"{name} lower bound of the inner interval")
        high90 = ledger.read(f"{base}/ci90_high", f"{name} upper bound of the inner interval")
        n_used = ledger.read(f"{base}/n_used", f"{name} rows used")
        ax.plot([low90, high90], [y, y], color=BLUE, lw=_THICK, solid_capstyle="butt", zorder=3)
        ax.plot([low95, high95], [y, y], color=BLACK, lw=_THIN, zorder=4)
        ax.plot([value], [y], marker="D", color=VERMILLION, ms=5, zorder=5, ls="none")
        lows += [low95, low90]
        highs += [high95, high90]
        shown = label if metric == main_metric or not metric else f"{label} ({metric})"
        tick_labels.append(f"{_wrap(shown, 24, inp.variant)}\nn = {n_used:,}")
        counts.append(n_used)
    ax.axvspan(lower, sesoi, color=ORANGE, alpha=0.25, lw=0, zorder=1)
    ax.axvline(0, color=BLACK, lw=1.0, ls="--", zorder=2)
    pad = 0.05 * (max(highs) - min(lows))
    ax.set_xlim(min(lows) - pad, max(highs) + pad)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(rows)), tick_labels)
    wrapped_measure = _wrap(measure, 70, inp.variant)
    ax.set_xlabel(wrapped_measure, fontsize=size)
    ax.grid(axis="x", color=GREY, alpha=0.3, lw=0.5)
    handles = [
        Line2D([], [], marker="D", color=VERMILLION, ls="none", ms=5, label="estimate"),
        Line2D([], [], color=BLUE, lw=_THICK, label=f"{_INTERVAL_90:.0%} interval"),
        Line2D([], [], color=BLACK, lw=_THIN, label=f"{CI_LEVEL:.0%} interval"),
        Line2D([], [], color=BLACK, lw=1.0, ls="--", label="no difference"),
        Rectangle((0, 0), 1, 1, color=ORANGE, alpha=0.25, label="smallest effect of interest"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12 - 0.07 * (1 + wrapped_measure.count("\n"))),
        ncol=3,
        fontsize=size - 1,
        frameon=False,
    )
    elements = _estimate_elements(ax, len(rows), sesoi, lower, counts, measure)
    return _finish(fig, ledger, elements, estimate_caption(hypothesis, rows))


def _estimate_elements(
    ax: Axes, n_rows: int, sesoi: float, lower: float, counts: list[int], measure: str
) -> dict[str, bool]:
    bars = [
        line
        for line in ax.lines
        if len(line.get_xdata()) == 2
        and line.get_ydata()[0] == line.get_ydata()[1]
        and line.get_xdata()[0] != line.get_xdata()[1]
    ]
    widths = {line.get_linewidth() for line in bars}
    both = len(widths) == 2 and all(
        sum(1 for line in bars if line.get_linewidth() == w) == n_rows for w in widths
    )
    zero = any(
        len(line.get_xdata()) == 2 and all(x == 0 for x in line.get_xdata()) for line in ax.lines
    )
    band = any(
        isinstance(patch, Rectangle)
        and abs(patch.get_x() - lower) < 1e-12
        and abs(patch.get_width() - (sesoi - lower)) < 1e-12
        for patch in ax.patches
    )
    ticks = [label.get_text() for label in ax.get_yticklabels()]
    n_labels = len(ticks) == len(counts) and all(
        tick.endswith(f"n = {n:,}") for tick, n in zip(ticks, counts, strict=True)
    )
    axis_label = "".join(ax.get_xlabel().split()) == "".join(measure.split())
    return {
        "zero_line": zero,
        "sesoi_band": band,
        "both_intervals": both,
        "n_labels": n_labels,
        "axis_label": axis_label,
    }


def estimate_caption(hypothesis: dict[str, Any], rows: list[tuple[str, str, str]]) -> str:
    hid = hypothesis["id"]
    estimand = hypothesis.get("estimand") or {}
    program = hypothesis.get("program") or {}
    exposure = (estimand.get("exposure") or {}).get("variable") or "the exposure"
    outcome = (estimand.get("outcome") or {}).get("variable") or "the outcome"
    reference = program.get("reference_level")
    contrast = [c for c in (estimand.get("exposure") or {}).get("contrast") or [] if c != reference]
    what = (
        f"{contrast[0]} compared with {reference} in {exposure}"
        if contrast and reference
        else f"the contrast of {exposure}"
    )
    shown = ["the main analysis"]
    shown += [label for label, _, _ in rows[1:] if label != "Validation source"]
    if any(label == "Validation source" for label, _, _ in rows):
        shown.append("the external validation")
    listed = ", ".join(shown[:-1]) + " and " + shown[-1] if len(shown) > 1 else shown[0]
    return (
        f"Estimated difference in {outcome} for {what}, for {hid}: {listed}. "
        "Points are estimates, thick bars {{ref:ci90_level}} and thin bars {{ref:ci_level}} "
        "confidence intervals; the shaded band is the smallest effect of interest "
        f"(plus or minus {{{{ref:{hid}.sesoi}}}})."
    )


# -- participant flow -----------------------------------------------------------------------------


def _step_label(step: str) -> str:
    if step == "part":
        return "Confirmation part"
    if step.startswith("filter "):
        return f"Filter: {step[len('filter ') :]}"
    return step.capitalize()


def draw_flow_diagram(inp: RenderInput) -> Rendered:
    ledger = Ledger(objects_of(inp.bundle, inp.plan))
    size = 6.5 + inp.variant
    base = f"bundle:/tables_and_figures/{inp.entry_index}/data/programs"
    programs = ledger.objects["bundle"]["tables_and_figures"][inp.entry_index]["data"]["programs"]
    line = size * 1.4 / 72  # inches per text line
    box_w, box_h, gap, side_w, pitch = 0.95, 0.62, 0.16, 1.25, 1.05
    scale = 1 + 0.15 * inp.variant
    column = (box_w + gap + side_w + 0.1) * scale
    width = column * len(programs) + 0.1
    wrap_main, wrap_side = int(14 / scale), int(21 / scale)
    n_steps = max(len(steps) for steps in programs.values())
    last_lines = max(
        3
        + sum(
            len(_wrap(f"{name}: x", wrap_side).split("\n"))
            for name in (steps[-1].get("missing") or {})
        )
        for steps in programs.values()
    )
    height = 0.45 + pitch * n_steps + max(0.0, last_lines * line - box_h)
    fig = _new_figure(width, height)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    for col, (experiment_id, steps) in enumerate(programs.items()):
        left = 0.1 + col * column
        mid_x = left + box_w / 2
        ax.text(
            mid_x, height - 0.15, experiment_id, ha="center", va="center",
            fontsize=size, fontweight="bold",
        )  # fmt: skip
        for s_index, step in enumerate(steps):
            at = f"{base}/{experiment_id}/{s_index}"
            top = height - 0.35 - s_index * pitch
            mid = top - box_h / 2
            rows = ledger.read(f"{at}/rows", f"{experiment_id} {step['step']} rows")
            text = (
                f"{_wrap(_step_label(step['step']), wrap_main)}\nn = {render_fact('count', rows)}"
            )
            ax.add_patch(Rectangle((left, top - box_h), box_w, box_h, fc="white", ec=BLACK, lw=0.8))
            ax.text(mid_x, mid, text, ha="center", va="center", fontsize=size)
            if not s_index:
                continue
            ax.annotate(
                "", xy=(mid_x, top), xytext=(mid_x, top + pitch - box_h),
                arrowprops={"arrowstyle": "-|>", "color": BLACK, "lw": 0.8},
            )  # fmt: skip
            excluded = ledger.difference(
                (f"{base}/{experiment_id}/{s_index - 1}/rows", f"{at}/rows"),
                f"{experiment_id} {step['step']} rows excluded",
            )
            side = f"Excluded: {render_fact('count', excluded)}"
            if step.get("missing"):
                side += "\n" + _wrap(
                    "missing values by variable (a row may miss several)", wrap_side
                )
                for variable in step["missing"]:
                    count = ledger.read(
                        f"{at}/missing/{variable}", f"{experiment_id} missing {variable}"
                    )
                    side += f"\n{variable}: {render_fact('count', count)}"
            ax.annotate(
                "", xy=(left + box_w + gap, mid), xytext=(left + box_w, mid),
                arrowprops={"arrowstyle": "-|>", "color": BLACK, "lw": 0.8},
            )  # fmt: skip
            ax.text(
                left + box_w + gap, top if step.get("missing") else mid, side, ha="left",
                va="top" if step.get("missing") else "center", fontsize=size,
                bbox={"boxstyle": "square,pad=0.3", "fc": "white", "ec": GREY, "lw": 0.8},
            )  # fmt: skip
    caption = (
        "Participant flow of the confirmation part for each hypothesis program, reported after "
        "the STROBE statement, item 13. Each box gives the rows left after its step; the box "
        "to its right gives the rows the step excluded. Missing values are counted per "
        "variable, and one row may miss several."
    )
    return _finish(fig, ledger, _flow_elements(programs, ax), caption)


def _flow_elements(programs: dict[str, list[dict[str, Any]]], ax: Axes) -> dict[str, bool]:
    shown = [text.get_text() for text in ax.texts]

    def appears(number: str, prefix: str) -> bool:
        pattern = re.compile(re.escape(prefix) + r"(?<![\d,])" + re.escape(number) + r"(?![\d,])")
        return any(pattern.search(text) for text in shown)

    counts = all(
        appears(render_fact("count", step["rows"]), "n = ")
        for steps in programs.values()
        for step in steps
    )
    exclusions = all(
        appears(render_fact("count", before["rows"] - after["rows"]), "Excluded: ")
        for steps in programs.values()
        for before, after in zip(steps, steps[1:], strict=False)
    )
    return {"counts_each_step": counts, "exclusions_each_step": exclusions}


# -- causal diagram -------------------------------------------------------------------------------


def draw_dag(inp: RenderInput) -> Rendered:
    _, hypothesis = _hypothesis(inp)
    ledger = Ledger(objects_of(inp.bundle, inp.plan))
    size = _size(inp)
    data = inp.bundle.tables_and_figures[inp.entry_index]["data"]
    program = hypothesis.get("program") or {}
    exposure = (program.get("exposure") or [""])[0]
    outcome = str(((hypothesis.get("estimand") or {}).get("outcome") or {}).get("variable"))
    adjustment = list(data.get("adjustment_set") or [])
    nodes = [str(node["name"]) for node in data.get("nodes") or []]
    unmeasured = {str(n["name"]) for n in data.get("nodes") or [] if not n.get("measured", True)}
    adjusted = [n for n in nodes if n in adjustment and n not in (exposure, outcome)]
    others = [n for n in nodes if n not in adjusted and n not in (exposure, outcome)]

    positions: dict[str, tuple[float, float]] = {exposure: (0.1, 0.5), outcome: (0.9, 0.5)}
    for row, y in ((adjusted, 0.88), (others, 0.12)):
        for i, name in enumerate(row):
            positions[name] = (0.5 if len(row) == 1 else 0.08 + 0.84 * i / (len(row) - 1), y)

    fig = _new_figure(_COLUMN * (1 + 0.25 * inp.variant), 3.0 + 0.4 * inp.variant)
    ax = fig.add_axes((0.02, 0.1, 0.96, 0.88))
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.1, 1.05)
    ax.axis("off")
    artists = {}
    for name in nodes:
        if name not in positions:
            continue
        if name == exposure:
            role = "exposure"
        elif name == outcome:
            role = "outcome"
        else:
            role = "adjustment" if name in adjusted else "other"
        colour = {"exposure": ORANGE, "outcome": SKY, "adjustment": GREEN, "other": "white"}[role]
        text = ax.text(
            *positions[name], name, ha="center", va="center", fontsize=size,
            fontweight="bold" if role in ("exposure", "outcome") else "normal",
            bbox={
                "boxstyle": "round,pad=0.35", "fc": colour, "ec": BLACK, "lw": 1.0,
                "ls": "--" if name in unmeasured else "-",
            },
            zorder=3,
        )  # fmt: skip
        text.set_gid(f"node:{role}:{name}")
        artists[name] = text
    for source, target in data.get("edges") or []:
        if source not in artists or target not in artists:
            continue
        ax.annotate(
            "", xy=positions[target], xytext=positions[source],
            arrowprops={
                "arrowstyle": "-|>",
                "color": BLACK,
                "lw": 0.9,
                "shrinkA": 1,
                "shrinkB": 2,
                "mutation_scale": 10,
                "patchA": artists[source].get_bbox_patch(),
                "patchB": artists[target].get_bbox_patch(),
            },
            zorder=1,
        )  # fmt: skip
    legend = [
        Rectangle((0, 0), 1, 1, fc=ORANGE, ec=BLACK, label="exposure"),
        Rectangle((0, 0), 1, 1, fc=SKY, ec=BLACK, label="outcome"),
        Rectangle((0, 0), 1, 1, fc=GREEN, ec=BLACK, label="adjustment set"),
        Rectangle((0, 0), 1, 1, fc="white", ec=BLACK, label="other variable"),
    ]
    ax.legend(
        handles=legend, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=4,
        fontsize=size - 1, frameon=False,
    )  # fmt: skip
    gids = {t.get_gid() for t in ax.texts}
    elements = {
        "exposure_marked": f"node:exposure:{exposure}" in gids,
        "outcome_marked": f"node:outcome:{outcome}" in gids,
        "adjustment_set_marked": bool(adjustment)
        and all(f"node:adjustment:{n}" in gids for n in set(adjustment) - {exposure, outcome}),
    }
    caption = (
        f"Assumed causal diagram for {hypothesis['id']}. The exposure {exposure} and the outcome "
        f"{outcome} are highlighted; the variables of the adjustment set are marked, and each "
        "arrow is an assumed cause."
    )
    return _finish(fig, ledger, elements, caption)


# -- design diagnosis -----------------------------------------------------------------------------


def draw_design_diagnosis(inp: RenderInput) -> Rendered:
    ledger = Ledger(objects_of(inp.bundle, inp.plan))
    size = _size(inp)
    data = inp.bundle.tables_and_figures[inp.entry_index]["data"]
    base = f"bundle:/tables_and_figures/{inp.entry_index}/data"
    ids = [hid for hid, item in data.items() if isinstance(item, dict) and "power" in item]
    fig = _new_figure(_COLUMN * (1 + 0.25 * inp.variant), 3.0 + 0.3 * inp.variant)
    ax = fig.add_subplot()
    ax.tick_params(labelsize=size)
    values = [ledger.read(f"{base}/{hid}/power", f"{hid} simulated power") for hid in ids]
    ax.bar(range(len(ids)), values, color=BLUE, width=0.6)
    for x, value in enumerate(values):
        inside = value >= 0.9
        ax.text(
            x, value - 0.03 if inside else value + 0.02, render_fact("power", value),
            ha="center", va="top" if inside else "bottom", fontsize=size,
            color="white" if inside else BLACK,
        )  # fmt: skip
    ax.set_xticks(range(len(ids)), ids)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Simulated power", fontsize=size)
    ax.grid(axis="y", color=GREY, alpha=0.3, lw=0.5)
    ax.set_axisbelow(True)
    labels = [t.get_text() for t in ax.texts]
    elements = {
        "full_axis": tuple(ax.get_ylim()) == (0.0, 1.0),
        "values_labelled": bool(ids) and all(render_fact("power", v) in labels for v in values),
    }
    caption = (
        "Simulated power of the confirmatory test of each hypothesis program on the twin. The "
        "vertical axis spans the whole range of power, and each bar is labelled with its value."
    )
    return _finish(fig, ledger, elements, caption)


RENDERERS: dict[str, Callable[[RenderInput], Rendered]] = {
    "estimate_interval": draw_estimate_interval,
    "flow_diagram": draw_flow_diagram,
    "dag": draw_dag,
    "design_diagnosis": draw_design_diagnosis,
}
