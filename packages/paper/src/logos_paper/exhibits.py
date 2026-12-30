"""The figures and tables of a paper, made from the rows the package froze.

An exhibit is found by its design, member, id and key (``facts`` keeps them in ``trace``), never by
the name of a file. A figure is drawn in the LaTeX source itself, from its rows, so a paper that is
downloaded holds its figures and nothing of the package is written again. A kind of figure this
module knows no drawing for is printed as the table of its rows."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

from logos_paper.facts import (
    DIGEST,
    LEVELS,
    SEVERAL,
    analysis_name,
    drawn_rows,
    extra_tables,
    finite,
    full_key,
    last,
    naming,
    reach,
    read_on,
    without_marks,
)

Json = dict[str, Any]
CITED = re.compile(r"\b(Figure|Table) (\d+)\b")
#: the ways a text names one or several of them: "Fig. 5", "Figures 3 and 4", "Tables 2–4"
_SEVERAL = re.compile(rf"\b(?:(Fig)(?:ure)?|Tab(?:le)?)(s)?\b\.?\s+((?(2){SEVERAL}|\d+))")
#: the figures whose rows are points of a curve: the columns of its axes, what they show, and the
#: column of a second curve to compare each with
CURVES = {
    "pr_curve": ("x", "y", "Recall", "Precision", None),
    "calibration": ("predicted", "observed", "Predicted risk", "Observed share", None),
    "decision_curve": ("threshold", "net_benefit", "Threshold", "Net benefit", "act_on_all"),
}


#: the columns whose values are the platform's own keys, not words of the data. ``level`` holds
#: either: the level of a result, or a category of a column ("A_B" and "A B" are two)
CLOSED = ("analysis", "conclusion", "metric", "part", "step", "kind")


MATTERS = "the smallest difference that matters"
#: the platform's keys a reader has a better word for
SAID = {
    "part": {"development": "development sample", "sealed": "held-out sample",
             "all_rows": "whole sample"},
    "step": {"version": "all records", "other_part": "records of this sample",
             "group_missing": "group known", "outside_groups": "in a compared group",
             "exposure_missing": "exposure known", "outcome_missing": "outcome known",
             "held_equal_missing": "adjustment columns known", "weight_missing": "positive weight"},
    "metric": {"roc_auc": "ROC AUC", "brier": "Brier score", "pr_auc": "PR AUC"},
    "analysis": {"main": "Main analysis", "platform_method": "Second estimation method"},
}  # fmt: skip
#: a conclusion in the words of the rule (``logos_design.rules``), for the side it speaks of
RULED = {"better_meaningful": "{} by a meaningful amount",
         "better_size_unclear": "{}, but the size is unclear", "worse": "{other}",
         "equivalent": "Practically equivalent", "inconclusive": "Inconclusive"}  # fmt: skip
_OTHER = {"higher": "Lower", "lower": "Higher", "better": "Worse"}


def _ruled(contents: Json, design: Any) -> dict[str, str]:
    """What each conclusion of a design's rule is called. The side is read where the rule's own
    words stand, after the names of the groups, which are the person's."""
    text = next((str((d.get("rule") or {}).get("text")) for d in contents.get("designs") or []
                 if d.get("design") == design), "")  # fmt: skip
    sides = re.findall(r"\bon the (higher|lower|better) side\b", text)
    if not sides:
        return {}
    return {k: v.format(sides[-1].capitalize(), other=_OTHER[sides[-1]])
            for k, v in RULED.items()}  # fmt: skip


def _label(said: Any) -> str:
    """A comparison by the names of what it compares: the platform writes a model as "a with
    model:a", the metric and the runs after it."""
    if " with model:" not in str(said):
        return str(said)
    short = _WITH_MODEL.sub("", str(said)).split(" in ", 1)[0]
    return " minus ".join(_model(x) for x in short.split(" minus "))


_WITH_MODEL = re.compile(r" with model:[^\s)]+")


def _plain(said: Any) -> str:
    """A sentence of the platform without its marks and its long names of models."""
    return (
        _WITH_MODEL.sub("", str(said))
        .replace("**", "")
        .replace(".;", ";")
        .replace("): it is this one.", "), so no other was made.")
    )


def _model(said: Any) -> str:
    """A model by its name: the platform writes "own:" before one the person brought."""
    return words(str(said or "").removeprefix("own:"))


def _part(r: Json) -> str:
    return f"({_value('part', r.get('part'))})" if r.get("part") else ""


def _value(column: str, value: Any) -> Any:
    if (said := SAID.get(column, {}).get(str(value))) is not None:
        return said
    ours = column in CLOSED or column == "level" and value in LEVELS
    return words(value) if value and ours else value


def words(value: Any) -> str:
    """A key of a closed list as words: ``missing_values``, ``rival:1``. The digest that tells two
    of the platform's keys apart says nothing to a reader."""
    return DIGEST.sub("", str(value)).replace("_", " ").replace(":", " ")


def number(value: Any) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int) and abs(value) >= 10_000:
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.3g}" if abs(value) < 1000 else f"{value:,.0f}"
    return str(value)


def exhibits(contents: Json, found: Json) -> list[Json]:
    """Every exhibit the fact sheet names, in its order: ``id``, ``title``, ``kind``, the ``rows``
    a reader is shown, what is said below it (``under``), and for a figure its ``plot`` or
    ``why_not``."""
    results = {v: k for k, v in found["trace"]["results"].items()}
    held = {_key(x): x if not x.get("rows") else {**x, "rows": _linked(contents, x)}
            for x in [*(contents.get("figures") or []), *(contents.get("tables") or []),
                      *extra_tables(contents)]}  # fmt: skip
    models = {str(d.get("design")): {str(c.get("id")): _model(c.get("model"))
                                     for c in d.get("configs") or [] if isinstance(c, dict)}
              for d in contents.get("designs") or []}  # fmt: skip
    out = []
    several = len(found["claims"]) > 1
    coded = {str(c) for x in (contents.get("data") or {}).get("decisions") or []
             if x.get("key") == "code" and x.get("state") == "open"
             for c in x.get("columns") or []}  # fmt: skip

    def shown(x: Json, at: Json) -> Json:
        points = _in_points(contents, x, at)
        of = models.get(str(at["design"])) or {}
        rows = [{**r, "config": f"{r['config']} {of[str(r['config'])]}"}
                if str(r.get("config")) in of else r for r in x["rows"]]  # fmt: skip
        made = _shown(_hundredfold(rows) if points else rows, results,
                      _ruled(contents, at["design"]), coded)  # fmt: skip
        heads = {"interval": _ends(found, at)} | (
            {k: f"{k} (percentage points)" for k in ("estimate", "difference")} if points else {}
        )
        return {**made, "rows": [{heads.get(k, k): v for k, v in r.items()} for r in made["rows"]]}

    def alone(x: Json) -> tuple[Json, str]:
        """An exhibit read on one sample says so in its title, and not on every row."""
        parts = {r.get("part") for r in x.get("rows") or []}
        if len(parts) != 1 or None in parts:
            return x, str(x.get("read_on") or "")
        return {**x, "rows": [{k: v for k, v in r.items() if k != "part"}
                              for r in x["rows"]]}, str(*parts)  # fmt: skip

    for f in found["figures"]:
        at = found["trace"]["figures"][f["id"]]
        figure = held[_key(at)]
        figure, part = alone({**figure, "rows": drawn_rows(figure.get("rows") or [])})
        f = {**f, "read_on": part}
        points = _in_points(contents, figure, at)
        plot, why = _plot(figure if not points else {
            **figure, "rows": _hundredfold(figure["rows"]),
            "references": _hundredfold(figure.get("references") or [])},
            models.get(str(at["design"])) or {}, _ends(found, at), points)  # fmt: skip
        out.append({"id": f["id"], "kind": "figure", "key": f["key"], "plot": plot, "sample": part,
                    "why_not": why, "title": _titled(f, several),
                    **(told := shown(figure, at)),
                    "under": [*told["under"], *(plot or {}).get("under", [])]}
                   if figure.get("rows") else
                   {"id": f["id"], "kind": "figure", "key": f["key"], "plot": None, "rows": [],
                    "why_not": "the package holds no rows for it", "title": _titled(f, several),
                    "under": []})  # fmt: skip
    for t in found["tables"]:
        table, part = alone(held[_key(at := found["trace"]["tables"][t["id"]])])
        t = {**t, "read_on": part}
        out.append({"id": t["id"], "kind": "table", "key": t["key"], "title": _titled(t, several),
                    "why_not": t.get("not_printed"),
                    "sample": part, **shown(table, at)})  # fmt: skip
    return out


RUNS = "lowest to highest run"


def _ends(found: Json, at: Json) -> str:
    """What the two ends of the estimates of a design are called."""
    mine = [r["interval"] for r in found["results"]
            if str(found["trace"]["results"][r["id"]]).startswith(f"{at['design']}/")]  # fmt: skip
    if at["key"] == "extra" or not mine:
        return "interval"
    if all(x.endswith("%") for x in mine):
        return f"{mine[0]} interval" if len({*mine}) == 1 and at["key"] != "robustness" else (
            "interval")  # fmt: skip
    return RUNS


def _in_points(contents: Json, x: Json, at: Json) -> bool:
    """Whether the estimates of an exhibit are differences of two shares, told as a reader says
    them. An analysis of the assistant's own may count in another unit: then all stay as they
    are."""
    metric = next((d.get("metric") for d in contents.get("designs") or []
                   if d.get("design") == at["design"]), None)  # fmt: skip
    values = [abs(r[k]) for r in x.get("rows") or [] for k in ("estimate", "difference", "low",
              "high") if finite(r.get(k))]  # fmt: skip
    return (metric == "risk_difference" and bool(values) and max(values) <= 1
            and (at["key"] in ("effect", "robustness", "subgroups")
                 or str(at["key"]).startswith("main_")
                 or at["key"] == "extra" and all(map(_of_shares, x["rows"]))))  # fmt: skip


def _of_shares(r: Json) -> bool:
    """Whether a row holds the two shares its difference is made of."""
    shares = [v for k, v in r.items() if k != "difference" and finite(v) and 0 <= v <= 1]
    return finite(r.get("difference")) and any(
        abs(a - b - r["difference"]) < 1e-9 for a in shares for b in shares)  # fmt: skip


def _hundredfold(rows: list[Json]) -> list[Json]:
    return [{k: 100 * v if k in ("estimate", "difference", "low", "high", "value") and finite(v)
             else v for k, v in r.items()} for r in rows]  # fmt: skip


def _linked(contents: Json, x: Json) -> list[Json]:
    """The rows of an exhibit, each with the whole key of its result, the sample it was read on and
    the name of its analysis: the assistant's rows leave that to the plan's row."""
    names = {r["analysis"]: r["name"] for r in x["rows"] if r.get("analysis") and r.get("name")}
    names |= {k: analysis_name(f) for d in contents.get("designs") or []
              if d.get("design") == x.get("design") for f in d.get("forks") or []
              if (k := f.get("id")) in names}  # fmt: skip
    return [{**r, **({"result": full_key(x, r)} if r.get("result") else {}),
             **({"part": read_on(contents, x.get("design"), r["part"])} if r.get("part") else {}),
             **({"name": names[r["analysis"]]} if r.get("analysis") in names else {}),
             # a count of rows is no estimate of the difference, and what else the assistant
             # computed (a mean, a share missing) may count in another unit
             **({"estimate": None} | ({} if r["estimate"] == r.get("n") else
                                      {"other value": r["estimate"]})
                if r.get("analysis") and r.get("low") is None and finite(r.get("estimate"))
                and (r.get("by") == "assistant" or r["estimate"] == r.get("n")) else {})}
            for r in x["rows"]]  # fmt: skip


def _key(x: Json) -> tuple:
    return tuple(x.get(k) for k in ("design", "member", "id", "key"))


def _on(said: str, sample: Any) -> str:
    """A title with the one sample its exhibit was read on, where it does not say so itself."""
    where = str(_value("part", sample)) if sample else ""
    return said if where.casefold() in said.casefold() else f"{said.rstrip('. ')} ({where})"


def _titled(x: Json, several: bool) -> str:
    said = _on(str(x["title"]), x.get("read_on"))
    return f"{x['hypothesis']}: {said}" if several and x.get("hypothesis") else said


#: of a row, what is said elsewhere: ``name`` is the analysis, the others are the platform's
_OURS = ("not_carried_out", "name", "order", "kind", "by", "why")


def _shown(rows: list[Json], results: dict[str, str], ruled: dict[str, str] | None = None,
           coded: Iterable[str] = ()) -> Json:  # fmt: skip
    """The rows as a reader is shown them: without empty columns, a result by its short id, an
    estimate with its interval; what an analysis was, or why it was not carried out, is said below
    them."""
    done = {r.get("analysis") for r in rows if r.get("by") == "assistant"}
    under = [f"{_analysis(r)}: {_plain(said)}" for r in rows
             if (said := r.get("not_carried_out") or r.get("why"))
             # one left to the assistant stands in the rows it made; a part that failed is told
             and not (r.get("kind") == "agent" and r.get("analysis") in done)]  # fmt: skip
    held = [r for r in rows if not r.get("not_carried_out")]
    ends = [(r["low"], r["high"]) for r in held
            if finite(r.get("low")) and finite(r.get("high"))]  # fmt: skip
    widths = [high - low for low, high in ends if high > low]  # equal ends tell no width
    if any(r.get("column") and "group" in r for r in held):
        return _characteristics(held, {*coded})
    # the level of a column is a category of the data, whatever word it is
    kept = [{k: results.get(str(v)) if k == "result" else
             v if k == "level" and r.get("column") else
             _called(r, held) if k == "analysis" else
             (ruled or {}).get(str(v)) or _value(k, v) if k == "conclusion" else
             _label(v) if k == "label" else _value(k, v)
             for k, v in _interval(r, min(widths, default=0.0)).items()
             if k not in _OURS and not (k == "label" and r.get("analysis"))
             # the sample a result was read on says its level
             and not (k == "level" and v in ("exploration", "confirmation"))}
            for r in held]  # fmt: skip
    columns = [c for c in dict.fromkeys(k for r in kept for k in r)
               if any(r.get(c) is not None for r in kept)]  # fmt: skip
    for c in columns:
        _even(kept, c)
    return {"rows": [{HEADS.get(c) or words(c): r.get(c) for c in columns} for r in kept],
            "under": list(dict.fromkeys(under))}  # fmt: skip


def _even(rows: list[Json], column: str) -> None:
    """As many decimals on every row of a column of measured numbers, so that they line up."""
    held = [r for r in rows if isinstance(r.get(column), float) and math.isfinite(r[column])]
    said = [number(r[column]) for r in held]
    if not held or any("e" in x or "," in x for x in said):
        return
    places = min(max(len(x.partition(".")[2]) for x in said), 5)
    for r in held:
        told = f"{r[column]:.{places}f}"
        r[column] = (told if float(told) or not r[column] else number(r[column])).replace("-", "−")


HEADS = {"part": "sample", "holds": "conclusion holds", "n": "rows"}


def _analysis(r: Json) -> str:
    """An analysis by the name a reader knows it by, or the one its author gave it."""
    key, name = r.get("analysis"), r.get("name")
    named = words(name) if DIGEST.search(str(name)) else name
    return SAID["analysis"].get(str(key)) or str(named or words(key))


def _called(r: Json, there: list[Json]) -> str:
    """An analysis, and where it made several rows of a sample, which of them this one is."""
    name = _analysis(r)
    alike = [x for x in there if _analysis(x) == name and x.get("part") == r.get("part")]
    told = r.get("label") and len(alike) > 1 and _label(r["label"]) != name
    return f"{name}: {_label(r['label'])}" if told else name


def _interval(r: Json, spread: float) -> Json:
    """The two ends of an interval as one value, with the decimals the narrowest one of the table
    can tell apart: every row then has as many."""
    low, high = r.get("low"), r.get("high")
    if not (finite(low) and finite(high)):
        return r
    told = {}
    for k, v in r.items():
        if k == "low":
            told["interval"] = f"{_digits(low, spread)} to {_digits(high, spread)}"
        elif k in ("estimate", "difference") and finite(v):
            told[k] = _digits(v, spread)
        elif k != "high":
            told[k] = v
    return told


def _digits(value: float, spread: float) -> str:
    """A value with the decimals that ``spread`` gives a meaning to, and never 0 for one that is
    not."""
    if spread <= 0:
        return number(float(value)).replace("-", "−")
    size = math.floor(math.log10(abs(value))) if value else 0
    told = 2 - math.floor(math.log10(spread))
    if (places := max(told, -size if value else 0, 0)) > 6:
        return f"{value:.{min(max(size + 1 + told, 3), 15)}g}".replace("-", "−")
    return f"{value:,.{places}f}".replace("-", "−")


#: the row of a characteristic that holds its median
MEDIAN = object()


def _percent(share: float) -> str:
    """A share, and never 0.0% for what was there or 100.0% for what was not all."""
    if 0 < share < 0.0005:
        return "<0.1%"
    return ">99.9%" if 0.9995 <= share < 1 else f"{share:.1%}"


def _named(value: Any) -> str:
    """A group or a category as the data write it; spaces that no page shows are said."""
    said = " ".join(str(value).split())
    return said if said == str(value) else f"{said} (with extra spaces)"


def _characteristics(rows: list[Json], coded: Iterable[str] = ()) -> Json:
    """One row for each characteristic of a sample, its groups side by side. What is said of a
    whole column with categories, its missing values and its difference, stands on a row of its
    own above them. No mean is told of a column in which some numbers stand for something else."""
    coded = {r["column"] for r in rows if finite(r.get("mean"))} & {*coded}
    apart = {(r.get("part"), r["column"]): r["value"] for r in rows
             if finite(r.get("value")) and r["column"] not in coded}  # fmt: skip
    least: dict[str, float] = {}
    for r in rows:
        if finite(r.get("sd")) and r["sd"] > 0:
            least[r["column"]] = min(least.get(r["column"], math.inf), r["sd"])
    groups = [r for r in rows if "value" not in r]
    none = bool(groups) and all(r.get("missing") == 0 for r in groups)
    missing = not none and any(finite(r.get("missing")) for r in groups)
    levels = any("level" in r for r in groups)
    out: dict[tuple, Json] = {}

    def row(r: Json, *level: Any) -> Json:
        what = r["column"]
        if level:
            what += (
                ", median (quartiles)"
                if level[0] is MEDIAN
                else (f": {'other values, grouped' if level[0] is None else _named(level[0])}")
            )
        return out.setdefault((r.get("part"), r["column"], *level), {
            "sample": _value("part", r.get("part")), "characteristic": what})  # fmt: skip

    for r in groups:
        at, group = (r.get("part"), r["column"]), _named(r["group"])
        if missing and finite(r.get("missing")):
            row(r)[f"{group}: missing"] = _percent(r["missing"])
        if at in apart:
            row(r)["standardized difference"] = f"{apart.pop(at):.2f}".replace("-", "−")
        told = row(r, r["level"]) if "level" in r else row(r)
        if finite(r.get("share")):
            told[group] = _percent(r["share"])
        if finite(r.get("mean")) and r["column"] not in coded:
            mean, sd, median, q25, q75 = (
                _digits(r[k], least.get(r["column"], 0.0)) if finite(r.get(k)) else "–"
                for k in ("mean", "sd", "median", "q25", "q75")
            )
            told["characteristic"] = f"{r['column']}, mean (SD)"
            told[group] = f"{mean} ({sd})"
            row(r, MEDIAN)[group] = f"{median} ({q25} to {q75})"
    for r in rows:  # the groups themselves are not told
        if (r.get("part"), r["column"]) in apart:
            row(r)["standardized difference"] = f"{r['value']:.2f}".replace("-", "−")
    named = dict.fromkeys(c for x in out.values() for c in x)
    order = sorted(
        named,
        key=lambda c: (
            c not in ("sample", "characteristic"),
            c == "standardized difference",
            c.endswith(": missing"),
        ),
    )
    under = []
    if coded:
        under.append(f"No mean or difference is given for {', '.join(sorted(coded))}: some of the "
                     "values are codes and no amounts.")  # fmt: skip
    if none:
        under.append("No cell of these characteristics was empty.")
    elif missing and levels:
        under.append("Shares are of the records that have a value.")
    if levels and "standardized difference" in named:
        under.append("The standardized difference of a characteristic with categories is the "
                     "largest over its categories.")  # fmt: skip
    if all(x["sample"] is None for x in out.values()):
        order.remove("sample")
    return {"rows": [{c: x.get(c) for c in order} for x in out.values()], "under": under}


def _plot(
    figure: Json, models: dict[str, str], ends: str = "interval", points: bool = False
) -> tuple[Json | None, str | None]:
    key, rows = figure.get("key"), figure.get("rows") or []
    under: list[str] = []
    if key in CURVES:
        return _curves(figure, models)
    if key in ("effect", "robustness", "subgroups"):
        marks = [
            {"label": f"{_compared(r, key)} {_part(r)}".strip(), "at": r["estimate"],
             "low": r.get("low"), "high": r.get("high")}
            for r in rows if finite(r.get("estimate"))
        ]  # fmt: skip
        lines = _lines(figure)
        if any(finite(m["low"]) for m in marks):
            under = [f"Each point is an estimate, and its line the {ends}."
                     if ends != RUNS else "Each point is a mean over the runs, and its line goes "
                     "from the lowest run to the highest."]  # fmt: skip
        axis = (f"Difference{' (percentage points)' if points else ''}, {ends}"
                + _dashed(lines, MATTERS))  # fmt: skip
    elif key == "balance":
        marks = [{"label": f"{r.get('column')} {_part(r)}".strip(),
                  "at": r["standardized_difference"], "low": None, "high": None}
                 for r in rows if finite(r.get("standardized_difference"))]  # fmt: skip
        lines = [{"at": 0.0, "zero": True}, *_lines(figure)]
        axis = "Standardized difference between the groups" + _dashed(
            lines, ", ".join(dict.fromkeys(f"{x['at']:g}" for x in lines if not x["zero"]))
        )
    elif key == "folds":
        several = len({r.get("result") for r in rows}) > 1
        marks = [{"label": f"{_label(r.get('label') or '') + ', ' if several else ''}fold "
                  f"{r.get('fold')} {_part(r)}".strip(), "at": r["difference"],
                  "low": None, "high": None}
                 for r in rows if finite(r.get("difference"))]  # fmt: skip
        lines = _lines(figure)
        axis = "Difference on each test fold" + _dashed(lines, MATTERS)
    elif key == "configs":
        marks = [
            {"label": f"{r.get('config')} {models.get(str(r.get('config')), '')} "
             f"{'(the baseline) ' if r.get('role') == 'baseline' else ''}{_part(r)}".strip(),
             "at": r["mean"], "low": r.get("lowest_fold"), "high": r.get("highest_fold")}
            for r in rows if finite(r.get("mean"))
        ]  # fmt: skip
        lines = []
        axis = f"{words(rows[0].get('metric') or 'score')}: mean, lowest and highest fold".strip()
    elif key == "flow":
        marks = [{"label": f"{_value('step', r.get('step'))} {_part(r)}".strip(), "bar": r["rows"]}
                 for r in rows if finite(r.get("rows"))]  # fmt: skip
        lines, axis = [], "Rows left after each step"
    elif key != "groups":
        return None, None  # its rows are printed as a table
    elif any("from" in r for r in rows):  # a numeric outcome: how the rows of a group spread
        spread: dict[str, list[tuple[float, float | None]]] = {}
        for r in rows:
            if finite(r.get("from")) and finite(r.get("to")):  # too few rows: no share is told
                spread.setdefault(f"{r.get('group')} {_part(r)}".strip(), []).append(
                    ((r["from"] + r["to"]) / 2, r["share"] if finite(r.get("share")) else None)
                )
        spread = _measured(spread)
        # a few far values would press all the others against the axis
        rare = reach(rows)
        far = min((x["nearly_all_values_up_to"] for x in rare.values()), default=math.inf)
        beyond = [f"Not drawn: values above {number(x['nearly_all_values_up_to'])} in {group}"
                  f"{_part({'part': part}) and ' ' + _part({'part': part})}, "
                  f"at least {_percent(x['share_beyond_at_least'])} of its rows."
                  for (part, group), x in rare.items()]  # fmt: skip
        spread = {k: [p for p in v if p[0] <= far] for k, v in spread.items()}
        if beyond and max(map(len, spread.values())) < 3:
            return None, "nearly all of its records fall in one or two of its ranges"
        if not spread:
            return None, None
        return {
            "curves": [{"label": k, "points": v, "dashed": False} for k, v in spread.items()],
            "levels": [],
            "diagonal": False,
            "axis": "Outcome (the middle of each range)",
            "up": "Share of the group's rows",
            "under": ["A gap in a line is a range that holds too few records to be told."]
            * any(y is None for v in spread.values() for _, y in v)
            + (beyond or ["The first and the last range also hold the values beyond them."]),
        }, None
    else:
        by = "share" if any(r.get("share") is not None for r in rows) else "mean"
        marks = [{"label": f"{r.get('group')} {_part(r)}".strip(), "bar": r[by],
                  **({"said": _percent(r[by])} if by == "share" else {})}
                 for r in rows if finite(r.get(by))]  # fmt: skip
        lines = []
        axis = "Share with the outcome" if by == "share" else "Mean of the outcome"
    if not marks:
        return None, "none of its rows holds a value to draw"
    return {"marks": marks, "lines": lines, "axis": axis, "under": under}, None


def _dashed(lines: list[Json], what: str) -> str:
    """What the dashed lines stand for, where one is drawn."""
    return f" (dashed: {what})" if any(not x["zero"] for x in lines) else ""


def _lines(figure: Json) -> list[Json]:
    """The values the marks are read against; a curve or a fold is no reference of the axis."""
    return [{"at": x["value"], "zero": x.get("kind") == "zero"}
            for x in figure.get("references") or []
            if x.get("axis") == "x" and finite(x.get("value"))]  # fmt: skip


def _curves(figure: Json, models: dict[str, str]) -> tuple[Json | None, str | None]:
    """One curve for each configuration and part of the rows, on two axes. A point without a value
    stays in it as None: a line drawn over it would show what was not measured."""
    at, up, across, along, beside = CURVES[figure["key"]]
    curves: dict[str, list[tuple[float, float | None]]] = {}
    against: dict[str, list[tuple[float, float | None]]] = {}
    for r in figure["rows"]:
        if not finite(r.get(at)):
            continue
        part = _part(r)
        config = f"{r.get('config')} {models.get(str(r.get('config')), '')}".strip()
        curves.setdefault(f"{config} {part}".strip(), []).append(
            (r[at], r[up] if finite(r.get(up)) else None))  # fmt: skip
        if beside:
            against.setdefault(f"{words(beside)} {part}".strip(), []).append(
                (r[at], r[beside] if finite(r.get(beside)) else None))  # fmt: skip
    curves = _measured(curves)
    if not curves:
        return None, "none of its rows holds a value to draw"
    ups = [y for v in curves.values() for _, y in v if y is not None]
    # a comparison that falls far below would flatten the curves it is there to be compared with
    floor = min(ups) - (max(ups) - min(ups) or abs(max(ups)))
    cut = any(y is not None and y < floor for v in against.values() for _, y in v)
    against = _measured({k: [(x, None if y is None or y < floor else y) for x, y in v]
                         for k, v in against.items()})  # fmt: skip
    held = figure.get("references") or []
    levels = {x["value"]: words(x.get("kind")) for x in held
              if x.get("axis") == "y" and finite(x.get("value"))}  # fmt: skip
    return {"curves": [{"label": k, "points": v, "dashed": k in against}
                       for k, v in {**curves, **against}.items()],
            "levels": [{"at": v, "label": k} for v, k in levels.items()],
            "diagonal": any(x.get("kind") == "diagonal" for x in held),
            "axis": across, "up": along,
            "under": [f"“{words(beside)}” is not drawn where it falls below the figure."]
            if cut else []}, None  # fmt: skip


def _measured(curves: dict[str, list]) -> dict[str, list]:
    """The curves that hold a value, each along its axis, a value before a gap at one place."""
    return {k: sorted(set(v), key=lambda p: (p[0], p[1] is None, p[1] or 0.0))
            for k, v in curves.items() if any(y is not None for _, y in v)}  # fmt: skip


def _compared(r: Json, key: str) -> str:
    if key == "robustness":
        said = (_analysis(r), _label(r.get("label") or ""))
        return ": ".join(dict.fromkeys(x for x in said if x))
    return _label(r.get("label") or _value("level", r.get("level")) or "difference")


def ticks(low: float, high: float) -> list[float]:
    """Four to seven round values that hold ``low`` and ``high`` between them."""
    span = (high - low) or abs(high) or 1.0
    unit = 10 ** math.floor(math.log10(span / 5))
    step = next(unit * k for k in (1, 2, 5, 10) if span / (unit * k) <= 5)
    first = math.floor(low / step + 1e-9)
    out = [first * step]
    while len(out) < 2 or out[-1] < high - step * 1e-9:
        out.append((first + len(out)) * step)
    # what the sum of steps leaves behind goes, whatever the size of the step
    return [round(x, max(0, 2 - math.floor(math.log10(step)))) for x in out]


def _each(m: re.Match[str], most: dict[str, int]) -> tuple[list[str], str]:
    """Every exhibit "Figures 1 and 3–5" names, and what it holds after them that names none."""
    kind = "Figure" if m[1] else "Table"
    said, rest = naming(m[3], most.get(kind, 0), m.string[m.end():])  # fmt: skip
    ends = [[int(x) for x in re.findall(r"\d+", part)]
            for part in re.split(r",\s*(?:and\s+)?|\s+and\s+", said)]  # fmt: skip
    if any(x[-1] - x[0] > 500 for x in ends):  # no range of exhibits
        return [], ""
    return [f"{kind} {i}" for x in ends for i in range(x[0], x[-1] + 1)], rest


def called_in(text: str, there: Iterable[str]) -> list[str]:
    """The exhibits of ``there`` a text calls, in its order."""
    most = last(there := [*there])
    return [x for x in dict.fromkeys(x for m in _SEVERAL.finditer(text)
                                     for x in _each(m, most)[0]) if x in there]  # fmt: skip


#: the sections before the results, and the exhibits of what was studied
BEFORE = ("Introduction", "Methods")
STUDIED = ("flow", "characteristics_groups", "characteristics_all", "balance")
#: the rows of a table that still stands among the results
LONG = 24


def placed(sections: dict[str, str], there: Iterable[Json]) -> dict[str, list[str]]:
    """The section each exhibit stands in: the first that calls it, but what was found is not
    shown among the methods that name it. What no other section calls ends the results."""
    waiting = {x["id"]: x for x in there}
    at: dict[str, list[str]] = {}
    for name, text in sections.items():
        at[name] = [x for x in called_in(text, waiting)
                    if name != "Abstract"
                    and (name not in BEFORE or waiting[x].get("key") in STUDIED)]  # fmt: skip
        if name == "Results":
            at[name] += [x for x in waiting if x not in at[name]]
        waiting = {k: x for k, x in waiting.items() if k not in at[name]}
    return at


def spoken_of(sections: dict[str, str], made: Iterable[Json],
              captions: dict[str, str] | None = None) -> list[Json]:  # fmt: skip
    """The exhibits the text calls, by the numbers it calls them, as its first readers see them."""
    made = [x for x in made if not x["why_not"]]
    called = called_in("\n".join(sections.values()), [x["id"] for x in made])
    return [_captioned(x, captions) for x in made if x["id"] in called]


def holding(there: Iterable[Json], sentence: str) -> tuple[Json, bool] | None:
    """The exhibit a passage a reader quotes is of, and whether it quotes its caption."""
    said = " ".join(re.sub(r"\*\*(?:Figure|Table) \d+\.\*\*", "", sentence).split())
    cells = [c for x in said.strip("| ").split("|") if (c := x.strip())]
    for x in there:
        if said and said.rstrip(".") in x["title"]:
            return x, True
        rows = [[number(v) for v in r.values()] for r in x["rows"]]
        # a row, a cell alone ("Campinas", "city: Campinas") or what is said below it
        if (
            cells in rows
            or said.lstrip("- ") in x["under"]
            or (len(cells) == 1 and any(cells[0].split(": ")[-1] in r for r in rows))
        ):
            return x, False
    return None


def _captioned(x: Json, captions: dict[str, str] | None) -> Json:
    said = (captions or {}).get(x["id"])
    return {**x, "title": _on(said, x.get("sample")) if said else x.get("title")}


def printed(
    sections: dict[str, str], made: Iterable[Json], captions: dict[str, str] | None = None
) -> tuple[Json, list[Json], list[str]]:
    """What a paper prints: its sections, pointing only at exhibits that are there; those exhibits
    (the ones the text cites and, with no figure cited, the main ones), numbered as a reader comes
    to them; and why another is not. ``captions``: what the author calls them."""
    made = {x["id"]: x for x in made}
    sections = {n: without_marks(s) for n, s in sections.items()}
    most = last(made)
    cited = dict.fromkeys(x for s in sections.values() for m in _SEVERAL.finditer(s)
                          for x in _each(m, most)[0])  # fmt: skip
    there = [x for x in cited if x in made and not made[x]["why_not"]]
    missing = [x for x in cited if x not in there]
    if not any(made[x]["kind"] == "figure" for x in there):
        there += [k for k, x in made.items() if x["key"] == "effect" and not x["why_not"]]
    # numbered as a reader comes to them; a long table stands after the text
    long = [
        x for x in there if made[x]["kind"] == "table" and len(made[x].get("rows") or ()) > LONG
    ]
    order = [x for at in placed(sections, [made[x] for x in there if x not in long]).values()
             for x in at]  # fmt: skip
    there = [*order, *(x for x in there if x not in order)]
    called = {x: f"{kind} {i}" for kind in ("Figure", "Table") for i, x in enumerate(
        (x for x in there if x.startswith(kind)), start=1)}  # fmt: skip
    called |= {x: f"{x.split()[0].lower()} that is not printed" for x in missing}

    def named(m: re.Match[str]) -> str:
        ids, rest = _each(m, most)
        if not ids:
            return m[0]
        said = [called[x] for x in ids]
        if said == ids:
            return m[0]
        if len(said) > 1 and all(x in there for x in ids):
            at = sorted(int(x.split()[1]) for x in said)
            if len(at) > 2 and at == [*range(at[0], at[-1] + 1)]:
                return f"{ids[0].split()[0]}s {at[0]}–{at[-1]}{rest}"
            return f"{ids[0].split()[0]}s {', '.join(map(str, at[:-1]))} and {at[-1]}{rest}"
        said = [x if i in there else f"a {x}" for i, x in zip(ids, said, strict=True)]
        told = said[0] if len(said) == 1 else f"{', '.join(said[:-1])} and {said[-1]}"
        begins = re.search(r"(?:^|[.!?]\s)\s*$", m.string[: m.start()])
        return (told[0].upper() + told[1:] if begins else told) + rest

    for x in missing:  # "(see Figure 7)" goes with it
        sections = {n: re.sub(rf"\s*\((?:see )?{x}\)", "", s) for n, s in sections.items()}
    sections = {n: _SEVERAL.sub(named, s) for n, s in sections.items()}
    ids_told = any(re.search(r"\bR\d+\b", s) for s in sections.values())
    notes = [f"{x} of the package is cited but not printed: "
             f"{made[x]['why_not'] if x in made else 'it holds no such exhibit'}."
             for x in missing]  # fmt: skip
    return sections, [
        {**_captioned(made[x], captions), "id": called[x],
         "rows": [r if ids_told else {k: v for k, v in r.items() if k != "result"}
                  for r in made[x].get("rows") or []]}
        for x in sorted(there, key=lambda x: (x.split()[0], int(called[x].split()[1])))
    ], notes  # fmt: skip
