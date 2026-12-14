"""What of a result may leave the runner beyond the S3 rule, applied after the firewall and before
it is posted.

A summary shows the first and 99th percentile in place of the minimum and the maximum, because
one row alone is the extreme. A ``table`` job's answers lose the earliest and latest year, and
the statistics of a column follow the same rule as a summary. It comes after the S3 rule
(``logos_contract.disclosure``), which the firewall applies first, so nothing here shows a count
that rule refuses."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from logos_contract import JobRequest, JobResult
from logos_contract.artifacts import Summary, Variable
from logos_contract.disclosure import DEFAULT_MIN_CELL, binary_ones_small
from logos_contract.jobs import ProfileResult, Recomputed

if TYPE_CHECKING:
    from logos_runner.profile import Tails

TOP_CODED = "top_coded"


def _summary(summary: Summary, tail: tuple[float, float] | None) -> Summary:
    if tail is None or summary.min is None:
        return summary
    return summary.model_copy(update={"min": tail[0], "max": tail[1]})


def _variable(v: Variable, tails: Tails) -> Variable:
    tail = tails.get(v.name)
    update: dict = {"summary": _summary(v.summary, tail)}
    if tail is not None and v.summary.min is not None:
        update["flags"] = [*v.flags, TOP_CODED]
    return v.model_copy(update=update)


def profile_result(profile: ProfileResult, tails: Tails) -> ProfileResult:
    return profile.model_copy(
        update={"variables": [_variable(v, tails) for v in profile.variables]}
    )


def recomputed(items: list[Recomputed], tails: Tails) -> list[Recomputed]:
    return [r.model_copy(update={"summary": _summary(r.summary, tails.get(r.name))}) for r in items]


_HIDDEN = {"value": None, "reason": "not shown: one row alone is the extreme"}


def _table(node: Any) -> Any:
    if isinstance(node, dict):
        if "min_year" in node:  # one row alone is the earliest or the latest year
            return dict(_HIDDEN)
        return {k: _table(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_table(v) for v in node]
    return node


_TAILS = ("p1", "p99")


def _statistics(found: dict | None) -> dict | None:
    """The statistics of one column with the tails in place of the extremes."""
    if found is None:
        return None
    rest = {k: v for k, v in found.items() if k not in _TAILS}
    return {**rest, "min": found["p1"], "max": found["p99"]}


def _marginal_statistics(entry: dict, min_cell: int) -> dict | None:
    """The statistics of a column of a ``marginals`` answer, and no mean or sd of a 0/1 column
    that gives back a small count of the cells that hold 1."""
    shown = _statistics(entry["statistics"])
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


def _answer(found: dict, min_cell: int = DEFAULT_MIN_CELL) -> dict:
    shown = _table(found)
    if "statistics" in found:
        shown["statistics"] = {c: _statistics(s) for c, s in found["statistics"].items()}
    for column, entry in (found.get("marginals") or {}).items():
        stats = entry.get("statistics") if isinstance(entry, dict) else None
        if stats is not None:
            shown["marginals"][column]["statistics"] = _marginal_statistics(entry, min_cell)
    return shown


def table_answers(answers: list[dict], min_cell: int = DEFAULT_MIN_CELL) -> list[dict]:
    return [_answer(a, min_cell) for a in answers]


def disclose(result: JobResult, request: JobRequest, tails: Tails) -> JobResult:
    """``result`` as it may leave the runner."""
    update: dict = {}
    if request.kind == "profile" and result.profile is not None:
        update["profile"] = profile_result(result.profile, tails)
    elif request.kind == "profile" and result.recomputed is not None:
        update["recomputed"] = recomputed(result.recomputed, tails)
    elif request.kind == "table" and result.table is not None:
        floors = [c.args.get("min_cell") for c in request.table.calls] if request.table else []
        floor = max([f for f in floors if isinstance(f, int)], default=DEFAULT_MIN_CELL)
        update["table"] = table_answers(result.table, floor)
    return result.model_copy(update=update)
