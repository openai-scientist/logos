"""The figures of the report. Each builder reads the member objects and returns a ``Draft``: an
SVG text, a title, one sentence on what to read from it and the ids of the results it was drawn
from. A builder returns ``None`` when the objects do not hold what the figure plots, so a missing
figure leaves no placeholder. Every plotted number is read from an object; nothing is computed
here but a position on the page."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from management.research.package import svg
from management.research.package.common import (
    BUNDLE,
    PLAN,
    SNAPSHOT,
    as_dict,
    as_list,
    get,
    is_number,
    main_id,
    main_result,
    main_verdict,
    plain,
)
from management.research.package.specs import specifications


@dataclass(frozen=True)
class Draft:
    kind: str
    title: str
    caption: str
    sources: tuple[str, ...]
    svg: str
    hypothesis_id: str | None = None


def _unit(rule: Mapping[str, Any], metric: Any) -> str:
    return str(rule.get("sesoi_unit") or f"estimate ({plain(metric or 'metric not recorded')})")


def _span(
    rows: Sequence[Mapping[str, Any]], margin: Any, *, include_zero: bool = True
) -> tuple[float, float]:
    values = [0.0] if include_zero else []
    for row in rows:
        values += [v for v in (row.get("value"), row.get("low"), row.get("high")) if is_number(v)]
    if is_number(margin) and include_zero:
        values += [-float(margin), float(margin)]
    return svg.padded(min(values), max(values))


def _interval_figure(
    rows: list[dict[str, Any]],
    *,
    margin: Any,
    unit: str,
    title: str,
    desc: str,
    planned_words: str,
) -> str:
    low, high = _span(rows, margin)
    x_of = svg.scale(low, high)
    entries = [
        ("null", "dashed line: 0, no effect"),
        ("planned", planned_words),
        ("comparison", "circle: a comparison"),
    ]
    if is_number(margin):
        entries.insert(
            0, ("band", f"shaded band: smaller than the margin that matters (±{svg.say(margin)})")
        )
    key, y = svg.legend(entries, 16)
    band = (-float(margin), float(margin)) if is_number(margin) else None
    body, bottom = svg.interval_rows(rows, x_of, y + 10, band)
    ruler, end = svg.axis(x_of, low, high, bottom + 2, unit)
    return svg.frame(end + 10, key + body + ruler, title, desc)


def specification_figure(objects: Mapping[str, Any], hypothesis: Mapping[str, Any]) -> Draft | None:
    rows = [r for r in specifications(objects, hypothesis) if r["value"] is not None]
    if not rows or (len(rows) == 1 and rows[0]["low"] is None):
        return None
    metric = rows[0]["metric"]
    rows = [r for r in rows if r["metric"] == metric]
    rule = hypothesis.get("decision_rule") or {}
    for row in rows:
        said = [str(row["verdict"])] if row.get("verdict") else []
        if row.get("n") is not None:
            said.append(f"{svg.say(row['n'])} rows")
        row["detail"] = "· " + " · ".join(said) if said else ""
    title = f"The estimate under each specification of {hypothesis.get('id')}"
    return Draft(
        "specifications",
        title,
        "Read down the rows: if the lines leave the shaded band or cross zero when the adjustment "
        "changes, the answer depends on that choice.",
        tuple(str(r["experiment_id"]) for r in rows),
        _interval_figure(
            rows,
            margin=rule.get("sesoi"),
            unit=_unit(rule, metric),
            title=title,
            desc="One row per specification: the estimate as a point and its 95% interval as a "
            "line, against the margin band and zero.",
            planned_words="diamond: the planned design",
        ),
        str(hypothesis.get("id")),
    )


def lock_figure(objects: Mapping[str, Any], hypothesis: Mapping[str, Any]) -> Draft | None:
    """The same design on the exploration rows before the lock and on the confirmation rows after
    it, for the planned design and for no adjustment."""
    first = as_dict(hypothesis.get("first_answer"))
    tried = [
        t
        for t in as_list(hypothesis.get("tried_designs"))
        if t.get("label") == "exploration" and not as_list(t.get("covariates"))
    ]
    specs = [r for r in specifications(objects, hypothesis) if r["value"] is not None]
    planned = next((r for r in specs if r["planned"]), None)
    plain_fit = next((r for r in specs if not r["covariates"] and not r["planned"]), None)
    rows: list[dict[str, Any]] = []
    sources: list[str] = []
    if first.get("estimate") is not None:
        rows.append(
            {
                "label": "Planned design, exploration rows (before the lock)",
                "value": first.get("estimate"),
                "low": first.get("ci_low"),
                "high": first.get("ci_high"),
                "detail": f"· {svg.say(first.get('n_used'))} rows",
                "planned": True,
                "metric": first.get("metric"),
            }
        )
        sources.append(str(first.get("job_id") or "first answer"))
    if planned:
        rows.append(
            {
                "label": "Planned design, confirmation rows (after the lock)",
                "value": planned["value"],
                "low": planned["low"],
                "high": planned["high"],
                "detail": f"· {svg.say(planned['n'])} rows",
                "planned": True,
                "metric": planned["metric"],
            }
        )
        sources.append(str(planned["experiment_id"]))
    if tried and tried[0].get("estimate") is not None:
        t = tried[0]
        rows.append(
            {
                "label": "No adjustment, exploration rows (before the lock)",
                "value": t.get("estimate"),
                "low": t.get("ci_low"),
                "high": t.get("ci_high"),
                "detail": f"· {svg.say(t.get('n_used'))} rows",
                "planned": False,
                "metric": t.get("metric"),
            }
        )
        sources.append(str(t.get("job_id") or "tried design"))
    if plain_fit:
        rows.append(
            {
                "label": "No adjustment, confirmation rows (after the lock)",
                "value": plain_fit["value"],
                "low": plain_fit["low"],
                "high": plain_fit["high"],
                "detail": f"· {svg.say(plain_fit['n'])} rows",
                "planned": False,
                "metric": plain_fit["metric"],
            }
        )
        sources.append(str(plain_fit["experiment_id"]))
    before = [r for r in rows if "exploration" in r["label"]]
    after = [r for r in rows if "confirmation" in r["label"]]
    if not before or not after:
        return None
    metric = rows[0]["metric"]
    rows = [r for r in rows if r["metric"] == metric]
    rule = hypothesis.get("decision_rule") or {}
    title = f"The design before and after the lock for {hypothesis.get('id')}"
    return Draft(
        "lock",
        title,
        "Compare each exploration row with the confirmation row of the same design: the design is "
        "the same on both sides of the lock, so a shift between them comes from the rows, not "
        "from a new choice.",
        tuple(sources),
        _interval_figure(
            rows,
            margin=rule.get("sesoi"),
            unit=_unit(rule, metric),
            title=title,
            desc="Estimates and 95% intervals of the planned design and of no adjustment, on the "
            "exploration rows before the lock and on the confirmation rows after it.",
            planned_words="diamond: the planned design",
        ),
        str(hypothesis.get("id")),
    )


def _bars(
    rows: Sequence[tuple[str, float, str]], x_of: Any, base: float, top: float
) -> tuple[str, float]:
    parts: list[str] = []
    for i, (label, value, said) in enumerate(rows):
        y = top + i * 40
        parts.append(svg.text(svg.LEFT, y + 13, svg.clip(label, 50)))
        parts.append(svg.text(svg.RIGHT, y + 13, said, css="b", anchor="end"))
        x0, x1 = x_of(base), x_of(value)
        width = max(x1 - x0, 2.0)
        parts.append(
            f'<rect class="bar" x="{svg.n1(x0)}" y="{svg.n1(y + 20)}" '
            f'width="{svg.n1(width)}" height="10"/>'
        )
    return "".join(parts), top + len(rows) * 40


def _heading(y: float, words: str) -> tuple[str, float]:
    return svg.text(svg.LEFT, y, words, css="b") + svg.line(
        svg.LEFT, y + 6, svg.RIGHT, y + 6
    ), y + 22


def sensitivity_figure(objects: Mapping[str, Any], hypothesis: Mapping[str, Any]) -> Draft | None:
    """What the bundle computed about a cause no column measures: the strength it would need, the
    estimate if it were as strong as a measured column, and the E-value."""
    bundle = get(objects, BUNDLE)
    hid = hypothesis.get("id")
    experiment = main_id(hypothesis)
    sens = as_dict(main_verdict(bundle, experiment).get("confounding_sensitivity"))
    robust = as_dict(sens.get("robustness"))
    evalue = next(
        (
            r
            for r in as_list(bundle.get("robustness"))
            if r.get("kind") == "confounding_evalue" and r.get("hypothesis_id") == hid
        ),
        {},
    )
    bounds = [b for b in as_list(robust.get("bounds")) if isinstance(b, dict)]
    benchmarks = as_list(as_dict(sens.get("benchmark_evalue")).get("by_covariate"))
    result = main_result(bundle, experiment)
    estimate = as_dict(result.get("estimate"))
    body, y = "", 22.0
    drawn = False
    strength = [
        (label, robust[key], f"{robust[key]:.3f}")
        for label, key in (
            ("Needed to bring the estimate to zero", "rv_q"),
            ("Needed to make the interval include zero", "rv_qa"),
        )
        if is_number(robust.get(key))
    ]
    for b in bounds:
        if is_number(b.get("r2dz_x")) and is_number(b.get("r2yz_dx")):
            name = str(b.get("covariate"))
            strength += [
                (f"Measured column {name}, with the exposure", b["r2dz_x"], f"{b['r2dz_x']:.5f}"),
                (f"Measured column {name}, with the outcome", b["r2yz_dx"], f"{b['r2yz_dx']:.5f}"),
            ]
    if strength:
        drawn = True
        head, y = _heading(y, "A. How strong a hidden cause would have to be")
        bars, y = _bars(strength, svg.scale(0.0, 1.0), 0.0, y)
        ruler, y = svg.axis(
            svg.scale(0.0, 1.0),
            0.0,
            1.0,
            y,
            "share of what the adjustment leaves unexplained (partial R²)",
        )
        body += head + bars + ruler
        y += 22
    fits = [
        {
            "label": f"If a hidden cause were as strong as {b.get('covariate')}",
            "value": b.get("adjusted_estimate"),
            "low": b.get("adjusted_lower"),
            "high": b.get("adjusted_upper"),
            "detail": "· interval includes zero" if b.get("ci_includes_zero") else "",
        }
        for b in bounds
        if b.get("adjusted_estimate") is not None
    ]
    refused = [b for b in bounds if b.get("adjusted_estimate") is None and b.get("gap")]
    if fits:
        drawn = True
        rows = [
            {
                "label": "The estimate as computed",
                "value": estimate.get("value"),
                "low": estimate.get("ci_low"),
                "high": estimate.get("ci_high"),
                "planned": True,
            },
            *fits,
        ]
        low, high = _span(rows, None)
        x_of = svg.scale(low, high)
        head, y = _heading(y, "B. Estimate under a benchmarked hidden cause")
        block, bottom = svg.interval_rows(rows, x_of, y)
        ruler, y = svg.axis(x_of, low, high, bottom + 2, "estimate; the dashed line is 0")
        body += head + block + ruler
        y += 22
    if refused:
        drawn = True
        if not fits:
            head, y = _heading(y, "B. Estimate under a benchmarked hidden cause")
            body += head
        for b in refused:
            gap = str(b.get("gap"))
            said = f"{b.get('covariate')}: no bound was computed. {gap[:1].upper()}{gap[1:]}"
            for part in svg.wrap(said, 62):
                body += svg.text(svg.LEFT, y + 12, part, css="m")
                y += 16
        y += 14
    e_rows: list[tuple[str, float, str]] = []
    if is_number(evalue.get("point")):
        e_rows.append(
            (
                "Risk ratio needed to explain the estimate away",
                evalue["point"],
                f"{evalue['point']:.2f}",
            )
        )
    if is_number(evalue.get("interval")):
        e_rows.append(
            (
                "Risk ratio needed to bring the interval to no effect",
                evalue["interval"],
                f"{evalue['interval']:.2f}",
            )
        )
    for item in benchmarks:
        if is_number(item.get("evalue")):
            e_rows.append(
                (
                    f"Measured column {item.get('covariate')}",
                    item["evalue"],
                    f"{item['evalue']:.2f}",
                )
            )
    if e_rows:
        drawn = True
        top = max(v for _, v, _ in e_rows) * 1.08
        x_of = svg.scale(1.0, max(top, 1.5))
        head, y = _heading(y, "C. E-value, on the risk ratio scale")
        bars, y = _bars(e_rows, x_of, 1.0, y)
        ruler, y = svg.axis(
            x_of, 1.0, max(top, 1.5), y, "risk ratio; 1 means no association needed"
        )
        body += head + bars + ruler
        if evalue.get("contrast"):
            for part in svg.wrap(f"Contrast: {evalue['contrast']}.", 66):
                body += svg.text(svg.LEFT, y + 14, part, css="m")
                y += 15
        y += 6
    if not drawn:
        return None
    title = f"Sensitivity of {hid} to a cause no column measures"
    return Draft(
        "sensitivity",
        title,
        "A hidden cause matters only if it is stronger than the measured columns shown here; "
        "refused bounds are listed with their reasons.",
        tuple(s for s in (experiment, f"{hid}:confounding_evalue" if evalue else "") if s),
        svg.frame(
            y + 8,
            body,
            title,
            "Strength a hidden cause would need, the estimate under measured benchmarks, and the "
            "E-value, as computed.",
        ),
        str(hid),
    )


_PART_ROLE = {
    "exploration": "Explored before the lock",
    "confirmation": "Held back until the lock",
    "reserve": "Kept apart from the main test",
}


def flow_figure(objects: Mapping[str, Any]) -> Draft | None:
    """The rows of the file, the three parts, and the rows each part kept."""
    snapshot, plan, bundle = get(objects, SNAPSHOT), get(objects, PLAN), get(objects, BUNDLE)
    parts = as_dict(as_dict(snapshot.get("split")).get("parts"))
    sources = as_list(snapshot.get("sources"))
    if not parts or not sources:
        return None
    hypotheses = as_list(plan.get("hypotheses"))
    first = as_dict(as_dict(hypotheses[0] if hypotheses else {}).get("first_answer"))
    program = main_id(hypotheses[0]) if hypotheses else ""
    flows = {
        p: v
        for entry in as_list(bundle.get("tables_and_figures"))
        if entry.get("chart_key") == "flow_diagram"
        for p, v in as_dict(as_dict(entry.get("data")).get("programs")).items()
    }
    confirm_used = main_result(bundle, program).get("n_used")
    file_lines = ["The file"] + [
        f"{s.get('filename')}: {s.get('rows')} rows, {s.get('columns')} columns" for s in sources
    ]
    file_box, file_h = svg.box(14, 10, 200, file_lines, strong=True)
    y = 10 + file_h + 22
    out, trunk_end = [file_box], y
    branches = []
    order = [n for n in _PART_ROLE if n in parts] + [n for n in parts if n not in _PART_ROLE]
    for name in order:
        rows = parts[name]
        left, left_h = svg.box(
            34, y, 150, [str(name).capitalize(), f"{svg.say(rows)} rows"], strong=True
        )
        right_lines = [_PART_ROLE.get(str(name), "")]
        if name == "exploration" and first.get("n_used") is not None:
            right_lines.append(f"Rows used for the first answer: {svg.say(first['n_used'])}")
        if name == "confirmation":
            for step in as_list(flows.get(program))[1:]:
                right_lines.append(f"After {step.get('step')}: {svg.say(step.get('rows'))} rows")
                for key in ("excluded", "removed", "dropped"):
                    if step.get(key) is not None:
                        right_lines.append(f"Excluded here: {svg.say(step[key])}")
                missing = as_dict(step.get("missing"))
                if missing:
                    right_lines.append(
                        "Missing values: " + ", ".join(f"{c} {m}" for c, m in missing.items())
                    )
            if confirm_used is not None:
                right_lines.append(f"Rows used for the main answer: {svg.say(confirm_used)}")
        right, right_h = svg.box(214, y, 252, [t for t in right_lines if t])
        height = max(left_h, right_h)
        mid = y + left_h / 2
        out += [left, right, svg.arrow(184, mid, 213, mid)]
        branches.append(mid)
        trunk_end = y + height
        y = trunk_end + 12
    trunk = svg.line(8, 10 + file_h / 2, 8, branches[-1])
    ties = svg.line(8, 10 + file_h / 2, 14, 10 + file_h / 2)
    for mid in branches:
        ties += svg.arrow(8, mid, 33, mid)
    title = "How the rows of the file were divided and used"
    return Draft(
        "flow",
        title,
        "Read from the file to the three parts and on to the rows each part kept; the main answer "
        "rests on the confirmation part only.",
        ("dataset snapshot split", *(p for p in flows)),
        svg.frame(
            y + 6,
            trunk + ties + "".join(out),
            title,
            "The rows of the file, the three parts they were divided into and the rows each "
            "part kept.",
        ),
    )


_LEVEL_KEYS = ("levels", "points", "groups", "bins", "rows")
_VALUE_KEYS = ("estimate", "value", "mean", "effect")
_LABEL_KEYS = ("label", "level", "bin", "group", "x")
_LOW_KEYS = ("ci_low", "lower", "low")
_HIGH_KEYS = ("ci_high", "upper", "high")


def _first(item: Mapping[str, Any], keys: Sequence[str]) -> Any:
    return next((item[k] for k in keys if item.get(k) is not None), None)


def group_rows(entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The levels of a dose-response or group table of the bundle, as plot rows; empty when the
    entry holds none in a form this reads."""
    data = as_dict(entry.get("data"))
    levels: list[Any] = next((as_list(data[k]) for k in _LEVEL_KEYS if as_list(data.get(k))), [])
    rows = []
    for item in levels:
        if not isinstance(item, dict):
            continue
        value = _first(item, _VALUE_KEYS)
        if not is_number(value):
            continue
        rows.append(
            {
                "label": str(_first(item, _LABEL_KEYS) or "group"),
                "value": value,
                "low": _first(item, _LOW_KEYS),
                "high": _first(item, _HIGH_KEYS),
                "detail": f"· {svg.say(item['n'])} rows" if is_number(item.get("n")) else "",
                "planned": False,
            }
        )
    return rows


def is_group_entry(entry: Mapping[str, Any]) -> bool:
    key = str(entry.get("chart_key") or "")
    return any(word in key for word in ("dose", "group", "level")) and key != "flow_diagram"


def group_figure(entry: Mapping[str, Any]) -> Draft | None:
    rows = group_rows(entry)
    if not rows:
        return None
    low, high = _span(rows, None)
    x_of = svg.scale(low, high)
    key, y = svg.legend([("null", "dashed line: 0")], 16)
    block, bottom = svg.interval_rows(rows, x_of, y + 8)
    ruler, end = svg.axis(x_of, low, high, bottom + 2, "estimate in each level")
    title = f"The estimate by level ({plain(entry.get('chart_key'))})"
    return Draft(
        "groups",
        title,
        "Read across the levels to see whether the estimate rises, falls or stays flat.",
        (str(entry.get("slot_id") or entry.get("chart_key")),),
        svg.frame(
            end + 10,
            key + block + ruler,
            title,
            "The estimate and its interval in each level of the exposure.",
        ),
    )
