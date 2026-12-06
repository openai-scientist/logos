"""The disclosure level of a local dataset, applied to a result after the firewall and before it
is posted. A file the Platform holds is never changed: the runner calls this only for a local one.

``standard`` shows the first and 99th percentile in place of the minimum and the maximum, because
one row alone is the extreme. ``strict`` rounds every count to 10, rounds mean and sd to two
significant figures and shows no minimum, quantile or maximum. A number of distinct values counts
levels, not rows: ``round_levels`` says how it shows.

A ``table`` job's answers lose the earliest and latest year at both levels; at ``strict`` every
count is rounded to 10 and every share to two decimals. The statistics of a column follow the
same rules as a summary. The level is a release policy the researcher sets; it comes after the S3
rule (``logos_contract.disclosure``), which the firewall applies first, so no level shows a count
that rule refuses."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from logos_analysis.counts import round_count, round_levels
from logos_contract import Disclosure, JobRequest, JobResult
from logos_contract.artifacts import Summary, Variable
from logos_contract.disclosure import DEFAULT_MIN_CELL, binary_ones_small
from logos_contract.jobs import ProfileResult, Recomputed

if TYPE_CHECKING:
    from logos_runner.profile import Tails

TOP_CODED = "top_coded"
STRICT_GAPS = (
    "Strict disclosure: counts are rounded to 10, so minimum detectable effects and group sizes "
    "are approximate.",
    "Strict disclosure: no minimum, maximum or quantile is shared; a synthetic copy of the data "
    "draws from a normal distribution with the mean and sd.",
    "Strict disclosure: quantile thresholds are not available to hypotheses.",
)


def _two_figures(value: float | None) -> float | None:
    return None if value is None else float(f"{value:.2g}")


def _optional_count(n: int | None) -> int | None:
    return None if n is None else round_count(n)


def _summary(summary: Summary, tail: tuple[float, float] | None, level: Disclosure) -> Summary:
    if level == "strict":
        return Summary(
            n_valid=round_count(summary.n_valid),
            n_missing=round_count(summary.n_missing),
            n_distinct=round_levels(summary.n_distinct, summary.n_valid),
            mean=_two_figures(summary.mean),
            sd=_two_figures(summary.sd),
        )
    if tail is None or summary.min is None:
        return summary
    return summary.model_copy(update={"min": tail[0], "max": tail[1]})


def _variable(v: Variable, tails: Tails, level: Disclosure) -> Variable:
    tail = tails.get(v.name)
    summary = _summary(v.summary, tail, level)
    update: dict = {"summary": summary}
    if level == "strict":
        update["values"] = [
            x.model_copy(update={"count": _optional_count(x.count)}) for x in v.values
        ]
    elif tail is not None and v.summary.min is not None:
        update["flags"] = [*v.flags, TOP_CODED]
    return v.model_copy(update=update)


def profile_result(profile: ProfileResult, tails: Tails, level: Disclosure) -> ProfileResult:
    variables = [_variable(v, tails, level) for v in profile.variables]
    update: dict = {"variables": variables}
    if level == "strict":
        split = profile.split
        update["n_rows"] = round_count(profile.n_rows)
        update["split"] = split.model_copy(
            update={
                "n_exploration": round_count(split.n_exploration),
                "n_confirmation": round_count(split.n_confirmation),
            }
        )
        update["report"] = profile.report.model_copy(
            update={"gaps": [*profile.report.gaps, *STRICT_GAPS]}
        )
    return profile.model_copy(update=update)


def recomputed(items: list[Recomputed], tails: Tails, level: Disclosure) -> list[Recomputed]:
    return [
        r.model_copy(update={"summary": _summary(r.summary, tails.get(r.name), level)})
        for r in items
    ]


_HIDDEN = {"value": None, "reason": "not shown at this disclosure level"}


def _table(node: Any, strict: bool) -> Any:
    if isinstance(node, dict):
        if "min_year" in node:  # one row alone is the earliest or the latest year
            return dict(_HIDDEN)
        return {k: _table(v, strict) for k, v in node.items()}
    if isinstance(node, list):
        return [_table(v, strict) for v in node]
    if strict and isinstance(node, int) and not isinstance(node, bool):
        return round_count(node)
    if strict and isinstance(node, float):
        return round(node, 2)
    return node


_SHOWN_WHEN_STRICT = ("mean", "sd")
_TAILS = ("p1", "p99")


def _two_figures_signed(number: dict | None) -> dict | None:
    return None if number is None else {**number, "abs": _two_figures(number["abs"])}


def _statistics(found: dict | None, strict: bool) -> dict | None:
    """The statistics of one column as the level shows them: the tails replace the extremes, and
    ``strict`` keeps only the mean and sd, to two significant figures."""
    if found is None:
        return None
    rest = {k: v for k, v in found.items() if k not in _TAILS}
    if strict:
        return {
            k: _two_figures_signed(v) if k in _SHOWN_WHEN_STRICT else None for k, v in rest.items()
        }
    return {**rest, "min": found["p1"], "max": found["p99"]}


def _marginal_statistics(entry: dict, strict: bool, min_cell: int) -> dict | None:
    """The statistics of a column of a ``marginals`` answer as the level shows them, and no mean or
    sd of a 0/1 column that gives back a small count of the cells that hold 1."""
    shown = _statistics(entry["statistics"], strict)
    stats = entry["statistics"]
    value = {
        k: None if stats.get(k) is None else _signed_value(stats[k]) for k in ("mean", "min", "max")
    }
    if shown is not None and binary_ones_small(
        value["mean"], value["min"], value["max"], entry.get("n"), min_cell, entry.get("distinct")
    ):
        shown = {**shown, "mean": None, "sd": None}
    return shown


def _signed_value(number: dict) -> float:
    return -number["abs"] if number["negative"] else number["abs"]


def _answer(found: dict, strict: bool, min_cell: int = DEFAULT_MIN_CELL) -> dict:
    shown = _table(found, strict)
    if strict and "distinct" in found:
        filled = found["filled"]
        shown["distinct"] = {c: round_levels(n, filled[c]) for c, n in found["distinct"].items()}
    if strict and "level_rows" in found:
        for column, rows in found["level_rows"].items():
            held = shown["level_rows"][column]
            held["unlisted"] = rows["unlisted"]  # a number of levels, not of rows
            # a level with rows that rounds to 0 is withheld: 0 says that no cell holds it
            held["counts"] = {
                v: None if n and not held["counts"][v] else held["counts"][v]
                for v, n in rows["counts"].items()
            }
    if "statistics" in found:
        shown["statistics"] = {c: _statistics(s, strict) for c, s in found["statistics"].items()}
    for column, entry in (found.get("marginals") or {}).items():
        stats = entry.get("statistics") if isinstance(entry, dict) else None
        if stats is not None:
            shown["marginals"][column]["statistics"] = _marginal_statistics(entry, strict, min_cell)
    return shown


def table_answers(
    answers: list[dict], level: Disclosure, min_cell: int = DEFAULT_MIN_CELL
) -> list[dict]:
    return [_answer(a, level == "strict", min_cell) for a in answers]


def disclose(result: JobResult, request: JobRequest, tails: Tails) -> JobResult:
    """``result`` as the dataset's disclosure level lets it leave the machine."""
    level = request.disclosure
    update: dict = {}
    if request.kind == "profile" and result.profile is not None:
        update["profile"] = profile_result(result.profile, tails, level)
    elif request.kind == "profile" and result.recomputed is not None:
        update["recomputed"] = recomputed(result.recomputed, tails, level)
    elif request.kind == "table" and result.table is not None:
        floors = [c.args.get("min_cell") for c in request.table.calls] if request.table else []
        floor = max([f for f in floors if isinstance(f, int)], default=DEFAULT_MIN_CELL)
        update["table"] = table_answers(result.table, level, floor)
    return result.model_copy(update=update)
